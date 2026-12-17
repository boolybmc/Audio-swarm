"""Modal Starter ($30/mo free credit, $28 soft cap) serverless GPU worker & deployable app.

Safe to import in CPU/hub environments without `modal` or `torch` installed, and without
live Modal credentials configured.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]

from packages.contracts import SynthesisRequest
from packages.mcp_gdrive_byos.b2_staging import B2Config, B2StagingClient


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Resolve `config/<filename>` by walking ancestors without fixed `parents[N]` indexing."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        if candidate.is_file():
            return candidate
    return Path("/root/config") / filename


DEFAULT_COMPUTE_POLICY_PATH = _resolve_config_path("compute_policy.yaml")
MODAL_APP_NAME = "audio-swarm-synth"
MODAL_SYNTH_FUNCTION_NAME = "synthesize_remix"
MODAL_ROFORMER_FUNCTION_NAME = "separate_stems_roformer"
MODAL_INPAINT_FUNCTION_NAME = "inpaint_stable_audio"
MODAL_MODELS_VOLUME_NAME = "audio-swarm-models-cache"
MODAL_MODELS_CACHE_MOUNT = "/models_cache"
MODAL_DEFAULT_TIMEOUT_SEC = 600
MODAL_STARTUP_TIMEOUT_SEC = 300
MODAL_COLD_WEIGHT_INIT_BUDGET_SEC = 90.0
MODAL_FFMPEG_TIMEOUT_SEC = 60
MODAL_SEPARATION_MODES: tuple[str, ...] = (
    "vocals_inst",
    "four_stem",
    "dereverb_clean_inst",
)
MODAL_ROFORMER_VOCAL_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODAL_ROFORMER_DEREVERB_CKPT = "deverb_bs_roformer_8_384dim_10depth.ckpt"
MODAL_SUPPORTED_ENGINES: tuple[str, ...] = (
    "ace_music_v1_flash",
    "magenta_rt3_layer",
    "ace_step_15_xl",
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "diffrhythm_plus",
    "stable_audio_sfx",
    "stem_lab_roformer",
    "stable_audio_3_inpaint",
)
MODAL_BASE_PIP_PACKAGES: tuple[str, ...] = (
    "boto3>=1.35",
    "numpy>=1.26",
    "scipy>=1.14",
    "soundfile>=0.12",
    "pydantic>=2.9",
    "pyyaml>=6.0",
    "torch>=2.4",
    "torchaudio>=2.4",
    "huggingface_hub>=0.26",
)
MODAL_EXTRA_PIP_PACKAGES: tuple[str, ...] = ("httpx>=0.27",)
MODAL_SURGERY_APT_PACKAGES: tuple[str, ...] = ("ffmpeg", "libsndfile1")
MODAL_SURGERY_PIP_PACKAGES: tuple[str, ...] = (
    "boto3>=1.35",
    "numpy>=1.26",
    "scipy>=1.14",
    "soundfile>=0.12",
    "pydantic>=2.9",
    "pyyaml>=6.0",
    "httpx>=0.27",
    "huggingface_hub>=0.26",
    "audio-separator>=0.24",
    "diffusers>=0.31",
    "transformers>=4.46",
    "accelerate>=1.0",
    "safetensors>=0.4",
)

modal: Any = None
try:
    import modal as _modal_sdk

    modal = _modal_sdk
except ImportError:  # pragma: no cover - optional in minimal CPU environments
    modal = None


class ModalPolicyViolationError(ValueError):
    """Raised when a Modal worker config violates $0/month free-tier guardrails."""


@dataclass(frozen=True)
class ModalCredentials:
    """Modal Starter API token credentials loaded from environment variables."""

    token_id: str
    token_secret: str = field(repr=False)


def load_modal_credentials_from_env(env: Mapping[str, str] | None = None) -> ModalCredentials:
    """Load Modal credentials from `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`."""
    source = env if env is not None else os.environ
    token_id = (source.get("MODAL_TOKEN_ID") or "").strip()
    token_secret = (source.get("MODAL_TOKEN_SECRET") or "").strip()
    missing: list[str] = []
    if not token_id:
        missing.append("MODAL_TOKEN_ID")
    if not token_secret:
        missing.append("MODAL_TOKEN_SECRET")
    if missing:
        raise ValueError(f"Missing required Modal environment variables: {', '.join(missing)}")
    return ModalCredentials(token_id=token_id, token_secret=token_secret)


@dataclass(frozen=True)
class ModalStarterPolicy:
    """Modal Starter policy loaded from `config/compute_policy.yaml`."""

    enabled: bool = True
    monthly_free_credit_usd: float = 30.0
    soft_cap_usd: float = 28.0
    default_gpu: str = "L4"
    fallback_gpu: str = "A10G"
    scaledown_window_sec: int = 15
    allow_region_pinning: bool = False
    allow_shared_endpoints: bool = False
    allow_sandboxes: bool = False
    volume_v2_cache_mount: str = MODAL_MODELS_CACHE_MOUNT
    max_concurrent_jobs: int = 2


@dataclass(frozen=True)
class ModalWorkerConfig:
    """Deployment specification for the Audio-swarm Modal serverless GPU worker."""

    app_name: str = MODAL_APP_NAME
    gpu: str = "L4"
    scaledown_window_sec: int = 15
    volume_name: str = MODAL_MODELS_VOLUME_NAME
    volume_v2_cache_mount: str = MODAL_MODELS_CACHE_MOUNT
    max_concurrent_jobs: int = 2
    monthly_spend_usd: float = 0.0
    region: str | None = None
    shared_endpoint: bool = False
    use_sandbox: bool = False


def load_modal_policy(policy_path: Path | None = None) -> ModalStarterPolicy:
    """Load `providers.modal_starter` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    if policy_path is None and not resolved.is_file():
        return ModalStarterPolicy()
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    cfg = raw.get("providers", {}).get("modal_starter", {})
    return ModalStarterPolicy(
        enabled=bool(cfg.get("enabled", True)),
        monthly_free_credit_usd=float(cfg.get("monthly_free_credit_usd", 30.0)),
        soft_cap_usd=float(cfg.get("soft_cap_usd", 28.0)),
        default_gpu=str(cfg.get("default_gpu", "L4")),
        fallback_gpu=str(cfg.get("fallback_gpu", "A10G")),
        scaledown_window_sec=int(cfg.get("scaledown_window_sec", 15)),
        allow_region_pinning=bool(cfg.get("allow_region_pinning", False)),
        allow_shared_endpoints=bool(cfg.get("allow_shared_endpoints", False)),
        allow_sandboxes=bool(cfg.get("allow_sandboxes", False)),
        volume_v2_cache_mount=str(cfg.get("volume_v2_cache_mount", MODAL_MODELS_CACHE_MOUNT)),
        max_concurrent_jobs=int(cfg.get("max_concurrent_jobs", 2)),
    )


def validate_modal_config(
    config: ModalWorkerConfig,
    *,
    policy_path: Path | None = None,
) -> ModalWorkerConfig:
    """Validate a `ModalWorkerConfig` against all $0/month Modal Starter guardrails."""
    policy = load_modal_policy(policy_path)
    allowed_gpus = {policy.default_gpu, policy.fallback_gpu}

    if not policy.enabled:
        raise ModalPolicyViolationError("Modal Starter provider is disabled in compute_policy.yaml")
    if config.gpu not in allowed_gpus:
        raise ModalPolicyViolationError(
            f"GPU '{config.gpu}' not permitted; allowed: {sorted(allowed_gpus)}"
        )
    if (
        config.scaledown_window_sec <= 0
        or config.scaledown_window_sec > policy.scaledown_window_sec
    ):
        raise ModalPolicyViolationError(
            f"scaledown_window_sec ({config.scaledown_window_sec}) must be within "
            f"1..{policy.scaledown_window_sec}s"
        )
    if config.volume_v2_cache_mount != policy.volume_v2_cache_mount:
        raise ModalPolicyViolationError(
            f"volume_v2_cache_mount must be '{policy.volume_v2_cache_mount}'"
        )
    if config.max_concurrent_jobs <= 0 or config.max_concurrent_jobs > policy.max_concurrent_jobs:
        raise ModalPolicyViolationError(
            f"max_concurrent_jobs ({config.max_concurrent_jobs}) exceeds cap "
            f"{policy.max_concurrent_jobs}"
        )
    if config.monthly_spend_usd >= policy.soft_cap_usd:
        raise ModalPolicyViolationError(
            f"Modal monthly spend ${config.monthly_spend_usd:.2f} reached soft cap "
            f"${policy.soft_cap_usd:.2f}; overflow to Kaggle/Colab"
        )
    if config.region is not None and not policy.allow_region_pinning:
        raise ModalPolicyViolationError("Modal region pinning is forbidden by compute_policy.yaml")
    if config.shared_endpoint and not policy.allow_shared_endpoints:
        raise ModalPolicyViolationError(
            "Modal Shared Endpoints are forbidden by compute_policy.yaml"
        )
    if config.use_sandbox and not policy.allow_sandboxes:
        raise ModalPolicyViolationError("Modal Sandboxes are forbidden by compute_policy.yaml")

    return config


def build_modal_function_kwargs(
    config: ModalWorkerConfig | None = None,
    *,
    use_fallback_gpu: bool = False,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Return validated kwargs for `@app.function(...)` without requiring live Modal creds."""
    policy = load_modal_policy(policy_path)
    cfg = config if config is not None else ModalWorkerConfig(gpu=policy.default_gpu)
    if use_fallback_gpu:
        cfg = ModalWorkerConfig(
            app_name=cfg.app_name,
            gpu=policy.fallback_gpu,
            scaledown_window_sec=cfg.scaledown_window_sec,
            volume_name=cfg.volume_name,
            volume_v2_cache_mount=cfg.volume_v2_cache_mount,
            max_concurrent_jobs=cfg.max_concurrent_jobs,
            monthly_spend_usd=cfg.monthly_spend_usd,
            region=cfg.region,
            shared_endpoint=cfg.shared_endpoint,
            use_sandbox=cfg.use_sandbox,
        )
    validated = validate_modal_config(cfg, policy_path=policy_path)
    return {
        "gpu": validated.gpu,
        "scaledown_window": validated.scaledown_window_sec,
        "max_containers": validated.max_concurrent_jobs,
        "volumes": {validated.volume_v2_cache_mount: validated.volume_name},
    }


def build_modal_deploy_spec(policy_path: Path | None = None) -> dict[str, Any]:
    """Return validated Modal deploy specification enforcing L4 -> A10G & $0 guardrails."""
    policy = load_modal_policy(policy_path)
    primary = validate_modal_config(
        ModalWorkerConfig(
            app_name=MODAL_APP_NAME,
            gpu=policy.default_gpu,
            scaledown_window_sec=policy.scaledown_window_sec,
            volume_name=MODAL_MODELS_VOLUME_NAME,
            volume_v2_cache_mount=policy.volume_v2_cache_mount,
            max_concurrent_jobs=policy.max_concurrent_jobs,
        ),
        policy_path=policy_path,
    )
    fallback = validate_modal_config(
        ModalWorkerConfig(
            app_name=MODAL_APP_NAME,
            gpu=policy.fallback_gpu,
            scaledown_window_sec=policy.scaledown_window_sec,
            volume_name=MODAL_MODELS_VOLUME_NAME,
            volume_v2_cache_mount=policy.volume_v2_cache_mount,
            max_concurrent_jobs=policy.max_concurrent_jobs,
        ),
        policy_path=policy_path,
    )
    return {
        "app_name": primary.app_name,
        "function_name": MODAL_SYNTH_FUNCTION_NAME,
        "default_gpu": primary.gpu,
        "fallback_gpu": fallback.gpu,
        "gpu_preference": [primary.gpu, fallback.gpu],
        "scaledown_window": primary.scaledown_window_sec,
        "max_containers": primary.max_concurrent_jobs,
        "volume_name": primary.volume_name,
        "volume_mount": primary.volume_v2_cache_mount,
        "volume_version": 2,
        "timeout": MODAL_DEFAULT_TIMEOUT_SEC,
        "startup_timeout": MODAL_STARTUP_TIMEOUT_SEC,
        "region": None,
        "shared_endpoint": False,
        "use_sandbox": False,
    }


def build_modal_surgery_deploy_spec(policy_path: Path | None = None) -> dict[str, Any]:
    """Return validated Modal Pass 4 Audio Surgery deploy spec (isolated image + snapshots)."""
    policy = load_modal_policy(policy_path)
    primary = validate_modal_config(
        ModalWorkerConfig(
            app_name=MODAL_APP_NAME,
            gpu=policy.default_gpu,
            scaledown_window_sec=policy.scaledown_window_sec,
            volume_name=MODAL_MODELS_VOLUME_NAME,
            volume_v2_cache_mount=policy.volume_v2_cache_mount,
            max_concurrent_jobs=policy.max_concurrent_jobs,
        ),
        policy_path=policy_path,
    )
    return {
        "app_name": primary.app_name,
        "roformer_function_name": MODAL_ROFORMER_FUNCTION_NAME,
        "inpaint_function_name": MODAL_INPAINT_FUNCTION_NAME,
        "gpu": primary.gpu,
        "scaledown_window": primary.scaledown_window_sec,
        "max_containers": primary.max_concurrent_jobs,
        "volume_name": primary.volume_name,
        "volume_mount": primary.volume_v2_cache_mount,
        "volume_version": 2,
        "timeout": MODAL_DEFAULT_TIMEOUT_SEC,
        "startup_timeout": MODAL_STARTUP_TIMEOUT_SEC,
        "enable_memory_snapshot": True,
        "region": None,
        "shared_endpoint": False,
        "use_sandbox": False,
    }


def _resolve_b2_config_for_worker(b2_config: Mapping[str, str] | None) -> B2Config:
    """Resolve `B2Config` from explicit call-time dict or container environment variables."""
    if not b2_config:
        return B2Config.from_env()

    normalized_env: dict[str, str] = {}
    endpoint = (b2_config.get("endpoint_url") or b2_config.get("B2_ENDPOINT_URL") or "").strip()
    bucket = (b2_config.get("bucket_name") or b2_config.get("B2_BUCKET_NAME") or "").strip()
    key_id = (
        b2_config.get("access_key_id")
        or b2_config.get("B2_KEY_ID")
        or b2_config.get("B2_ACCESS_KEY_ID")
        or ""
    ).strip()
    app_key = (
        b2_config.get("secret_access_key")
        or b2_config.get("B2_APP_KEY")
        or b2_config.get("B2_APPLICATION_KEY")
        or ""
    ).strip()
    region = (b2_config.get("region_name") or b2_config.get("B2_REGION") or "").strip()

    if endpoint:
        normalized_env["B2_ENDPOINT_URL"] = endpoint
    if bucket:
        normalized_env["B2_BUCKET_NAME"] = bucket
    if key_id:
        normalized_env["B2_KEY_ID"] = key_id
    if app_key:
        normalized_env["B2_APP_KEY"] = app_key
    if region:
        normalized_env["B2_REGION"] = region
    return B2Config.from_env(normalized_env)


def _detect_gpu_runtime() -> tuple[str, str]:
    """Detect active GPU hardware via optional `torch.cuda` without requiring torch at import."""
    try:
        torch_mod: Any = importlib.import_module("torch")
        if bool(torch_mod.cuda.is_available()):
            device_name = str(torch_mod.cuda.get_device_name(0)).upper()
            if "A100" in device_name:
                return "A100", "modal_a100"
            if "A10G" in device_name:
                return "A10G", "modal_a10g"
            if "L4" in device_name:
                return "L4", "modal_l4"
            return device_name, "modal_l4"
    except Exception:
        pass

    if os.environ.get("MODAL_TASK_ID") or os.environ.get("MODAL_IMAGE_ID"):
        return "L4", "modal_l4"
    return "cpu_fallback", "modal_l4"


def _log_progress(stage: str, message: str) -> None:
    """Emit a timestamped, secret-free progress marker flushed immediately to Modal logs."""
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] [modal_worker:{stage}] {message}", flush=True)


def _snapshot_cache_state(cache_dir: Path) -> tuple[int, int]:
    """Return `(file_count, total_bytes)` under `cache_dir` to detect newly cached weights."""
    if not cache_dir.is_dir():
        return (0, 0)
    count = 0
    total_bytes = 0
    try:
        for entry in cache_dir.rglob("*"):
            if entry.is_file():
                count += 1
                total_bytes += entry.stat().st_size
    except OSError:
        return (count, total_bytes)
    return (count, total_bytes)


def _commit_volume_if_updated(
    volume: Any,
    before_state: tuple[int, int],
    after_state: tuple[int, int],
) -> bool:
    """Commit Modal Volume v2 only when weights/files were written to `/models_cache`."""
    if after_state == before_state or after_state[0] == 0:
        return False
    commit_fn = getattr(volume, "commit", None)
    if not callable(commit_fn):
        return False
    try:
        commit_fn()
        _log_progress(
            "volume_commit",
            f"Committed /models_cache updates (files={after_state[0]}, bytes={after_state[1]}).",
        )
        return True
    except Exception as exc:
        _log_progress("volume_commit", f"Volume commit skipped after error: {type(exc).__name__}")
        return False


def _decode_source_to_48k_stereo(source_path: Path, wav_path: Path) -> tuple[np.ndarray, int]:
    """Decode downloaded source audio (`.mp3`/`.wav`/`.aiff`) into stereo 48 kHz float64."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(source_path),
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s24le",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=MODAL_FFMPEG_TIMEOUT_SEC,
            )
            if proc.returncode == 0 and wav_path.is_file():
                audio, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
                return np.asarray(audio, dtype=np.float64), int(sr)
        except subprocess.TimeoutExpired:
            _log_progress(
                "decode",
                f"ffmpeg decode timed out after {MODAL_FFMPEG_TIMEOUT_SEC}s; "
                "falling back to direct soundfile read.",
            )

    audio, sr = sf.read(str(source_path), dtype="float64", always_2d=True)
    stereo = np.asarray(audio, dtype=np.float64)
    if stereo.shape[1] == 1:
        stereo = np.repeat(stereo, 2, axis=1)
    elif stereo.shape[1] > 2:
        stereo = stereo[:, :2]
    return stereo, int(sr)


def _resolve_modal_engine(
    request: SynthesisRequest,
    conditioning: Mapping[str, Any],
    engine: str | None,
) -> str:
    """Resolve effective Modal synthesis engine (`ace_music_v1_flash`, `ace_step_15_xl`, etc.)."""
    explicit = (engine or "").strip()
    if explicit:
        return explicit
    from_cond = str(conditioning.get("requested_engine") or "").strip()
    if from_cond:
        return from_cond
    return request.engine


def _resolve_engine_cache_dir(resolved_engine: str, cache_dir: Path) -> Path:
    if resolved_engine == "ace_music_v1_flash":
        return cache_dir / "ace-music-v1-flash"
    return cache_dir / "ace-step-1.5-xl"


def _normalize_retake_at_sec(retake_at_sec: float | int | str | None) -> float | None:
    """Parse and validate optional `retake_at_sec` timestamp (> 0.0 seconds)."""
    if retake_at_sec is None:
        return None
    if isinstance(retake_at_sec, str):
        cleaned = retake_at_sec.strip()
        if not cleaned:
            return None
        try:
            val = float(cleaned)
        except ValueError:
            return None
    else:
        val = float(retake_at_sec)
    if not np.isfinite(val) or val <= 0.0:
        return None
    return round(val, 3)


def _splice_retake_audio(
    original_stereo: np.ndarray,
    transformed_stereo: np.ndarray,
    sample_rate: int,
    retake_at_sec: float,
) -> np.ndarray:
    """Preserve original audio before `retake_at_sec` and splice transformed audio after it."""
    orig = np.asarray(original_stereo, dtype=np.float64)
    trans = np.asarray(transformed_stereo, dtype=np.float64)
    if orig.ndim == 1:
        orig = np.column_stack([orig, orig])
    if trans.ndim == 1:
        trans = np.column_stack([trans, trans])

    total_samples = min(orig.shape[0], trans.shape[0])
    if total_samples == 0:
        return trans

    split_idx = round(retake_at_sec * float(sample_rate))
    if split_idx <= 0:
        return trans
    if split_idx >= total_samples:
        return orig[:total_samples].copy()

    spliced = np.empty((total_samples, 2), dtype=np.float64)
    spliced[:split_idx] = orig[:split_idx]
    spliced[split_idx:] = trans[split_idx:total_samples]

    # Short 15 ms equal-power crossfade after split_idx to avoid boundary clicks
    fade_len = min(round(0.015 * sample_rate), total_samples - split_idx)
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)[:, None]
        spliced[split_idx : split_idx + fade_len] = (
            orig[split_idx : split_idx + fade_len] * (1.0 - ramp)
            + trans[split_idx : split_idx + fade_len] * ramp
        )
    return spliced


def _try_run_ace_step_15_xl_gpu(
    request: SynthesisRequest,
    *,
    source_wav_path: Path,
    output_wav_path: Path,
    conditioning: Mapping[str, Any],
    cache_dir: Path,
    resolved_engine: str | None = None,
    retake_at_sec: float | None = None,
) -> tuple[bool, str | None]:
    """Attempt ACE-Music v1 Flash / ACE-Step 1.5 XL GPU inference when cached weights are ready.

    Never initiates an unbounded multi-GB Hugging Face download during a cold-start request:
    when the target `/models_cache/<engine>` directory is not pre-populated, returns immediately
    so the fast GPU-accelerated torch/DSP club remix path completes well within timeout.
    """
    active_engine = resolved_engine or request.engine
    if not (active_engine.startswith("ace_step_15") or active_engine == "ace_music_v1_flash"):
        _log_progress(
            "model_cache",
            f"Engine '{active_engine}' does not use ACE cache; using fast remix path.",
        )
        return False, "unsupported_neural_engine"

    try:
        torch_mod: Any = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            _log_progress("model_cache", "CUDA unavailable; skipping neural GPU inference path.")
            return False, "cuda_unavailable"
    except Exception:
        _log_progress("model_cache", "PyTorch unavailable; skipping neural GPU inference path.")
        return False, "torch_unavailable"

    model_dir = _resolve_engine_cache_dir(active_engine, cache_dir)
    if not model_dir.is_dir() or not any(model_dir.iterdir()):
        _log_progress(
            "model_cache",
            f"No pre-populated weights at '{model_dir}'; skipping cold HF download to stay within "
            f"{MODAL_COLD_WEIGHT_INIT_BUDGET_SEC:g}s cold-start budget.",
        )
        return False, "weights_not_cached"

    # ACE Music V1 Flash partial-song retake CLI path (`acemusic retake --at <sec>`)
    acemusic_bin = shutil.which("acemusic")
    if active_engine == "ace_music_v1_flash" and retake_at_sec is not None and acemusic_bin:
        prompt = str(conditioning.get("text_prompt") or "UK garage club remix 132 BPM")
        _log_progress(
            "model_cache",
            f"Invoking acemusic retake --at {retake_at_sec:g}s with cached weights '{model_dir}'.",
        )
        try:
            proc = subprocess.run(
                [
                    acemusic_bin,
                    "retake",
                    "--input",
                    str(source_wav_path),
                    "--output",
                    str(output_wav_path),
                    "--at",
                    f"{retake_at_sec:g}",
                    "--prompt",
                    prompt,
                    "--checkpoint-dir",
                    str(model_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=int(MODAL_COLD_WEIGHT_INIT_BUDGET_SEC),
            )
            if (
                proc.returncode == 0
                and output_wav_path.is_file()
                and output_wav_path.stat().st_size > 0
            ):
                return True, None
            return False, f"acemusic_retake_exit_{proc.returncode}"
        except Exception as exc:
            return False, f"acemusic_retake_error:{type(exc).__name__}"

    try:
        acestep_mod: Any = importlib.import_module("acestep.pipeline_ace_step")
        pipeline_cls: Any = getattr(acestep_mod, "ACEStepPipeline", None)
        if pipeline_cls is None:
            _log_progress("model_cache", "ACEStepPipeline class missing; using GPU remix fallback.")
            return False, "acestep_pipeline_missing"

        _log_progress(
            "model_cache",
            f"Loading neural weights for engine='{active_engine}' from '{model_dir}'.",
        )
        pipeline = pipeline_cls(checkpoint_dir=str(model_dir), dtype="bfloat16")
        prompt = str(conditioning.get("text_prompt") or "UK garage club remix 132 BPM")
        pipeline(
            prompt=prompt,
            audio_duration=float(request.duration_sec),
            src_audio_path=str(source_wav_path),
            ref_audio_strength=float(request.cover_strength),
            save_path=str(output_wav_path),
        )
        if output_wav_path.is_file() and output_wav_path.stat().st_size > 0:
            return True, None
        return False, "empty_neural_output"
    except Exception as exc:
        _log_progress(
            "model_cache",
            f"Neural inference unavailable ({type(exc).__name__}); using fast GPU/DSP fallback.",
        )
        return False, f"neural_error:{type(exc).__name__}"


def _run_neural_engine_with_budget(
    *,
    budget_sec: float,
    runner_fn: Callable[[], tuple[bool, str | None]],
) -> tuple[bool, str | None]:
    """Bound neural weight loading / inference so cold fetches never stall Modal past budget."""
    bounded = max(0.01, float(budget_sec))
    done_event = threading.Event()
    outcome: list[tuple[bool, str | None]] = []

    def _target() -> None:
        try:
            outcome.append(runner_fn())
        except Exception as exc:
            outcome.append((False, f"neural_error:{type(exc).__name__}"))
        finally:
            done_event.set()

    worker = threading.Thread(target=_target, name="modal-neural-init-guard", daemon=True)
    worker.start()
    if not done_event.wait(timeout=bounded):
        _log_progress(
            "model_cache",
            f"Neural weight init/inference exceeded {bounded:g}s budget; switching immediately to "
            "fast GPU/DSP club remix fallback.",
        )
        return False, f"cold_init_budget_exceeded_{bounded:g}s"
    return outcome[0] if outcome else (False, "neural_no_outcome")


def _prepare_band_split_for_club_remix(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    request: SynthesisRequest,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Apply 28 Hz LR4 HPF and 130 Hz mono-sub/stereo-high split (zero pedalboard HPF/Limiter)."""
    working = np.asarray(stereo, dtype=np.float64)
    if working.ndim == 1:
        working = np.column_stack([working, working])

    max_samples = round(float(request.duration_sec) * sample_rate)
    if request.stage == "drop_preview_16bar" and max_samples > 0 and working.shape[0] > max_samples:
        working = working[:max_samples]

    nyquist = 0.5 * float(sample_rate)
    if working.shape[0] < 64 or nyquist <= 200.0:
        return None

    hpf_norm = min(0.95, 28.0 / nyquist)
    sos_hpf = signal.butter(2, hpf_norm, btype="highpass", output="sos")
    cleaned = np.column_stack(
        [
            signal.sosfiltfilt(sos_hpf, working[:, 0]),
            signal.sosfiltfilt(sos_hpf, working[:, 1]),
        ]
    )

    xover_norm = min(0.95, 130.0 / nyquist)
    sos_lp = signal.butter(2, xover_norm, btype="lowpass", output="sos")
    sos_hp = signal.butter(2, xover_norm, btype="highpass", output="sos")

    low_l = signal.sosfiltfilt(sos_lp, cleaned[:, 0])
    low_r = signal.sosfiltfilt(sos_lp, cleaned[:, 1])
    low_mono = 0.5 * (low_l + low_r)
    high_l = signal.sosfiltfilt(sos_hp, cleaned[:, 0])
    high_r = signal.sosfiltfilt(sos_hp, cleaned[:, 1])
    return working, low_mono, high_l, high_r


def _try_run_torch_gpu_club_remix_conditioning(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    request: SynthesisRequest,
    conditioning: Mapping[str, Any],
) -> np.ndarray | None:
    """Run GPU-accelerated PyTorch CUDA club remix shaping when CUDA is available."""
    try:
        torch_mod: Any = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            return None
    except Exception:
        return None

    split = _prepare_band_split_for_club_remix(stereo, sample_rate, request=request)
    if split is None:
        return None

    _working, low_mono_np, high_l_np, high_r_np = split
    n_samples = low_mono_np.shape[0]
    bpm = max(90.0, min(180.0, float(conditioning.get("bpm") or 132.0)))
    swing_pct = max(45.0, min(75.0, float(conditioning.get("swing_ratio_pct") or 58.0)))
    cover_strength = max(0.15, min(0.95, float(request.cover_strength)))

    try:
        with torch_mod.no_grad():
            device = torch_mod.device("cuda")
            low_mono = torch_mod.as_tensor(low_mono_np, dtype=torch_mod.float32, device=device)
            high_l = torch_mod.as_tensor(high_l_np, dtype=torch_mod.float32, device=device)
            high_r = torch_mod.as_tensor(high_r_np, dtype=torch_mod.float32, device=device)

            t = torch_mod.arange(n_samples, dtype=torch_mod.float32, device=device) / float(
                sample_rate
            )
            beat_hz = bpm / 60.0
            swing_phase = (swing_pct - 50.0) / 50.0 * float(np.pi) * 0.35
            groove_depth = 0.04 + 0.06 * cover_strength
            groove_env = 1.0 - groove_depth * (
                0.5 * (1.0 - torch_mod.cos(2.0 * float(np.pi) * beat_hz * t + swing_phase))
            )

            mid = 0.5 * (high_l + high_r)
            side = 0.5 * (high_l - high_r)
            side_width = 1.0 + 0.12 * cover_strength
            drive = 1.0 + 0.18 * cover_strength
            drive_norm = float(np.tanh(drive))
            shaped_mid = (torch_mod.tanh(mid * drive) / drive_norm) * groove_env
            shaped_side = side * side_width * groove_env

            out_l = low_mono + shaped_mid + shaped_side
            out_r = low_mono + shaped_mid - shaped_side
            conditioned = torch_mod.stack([out_l, out_r], dim=1)

            peak = float(torch_mod.max(torch_mod.abs(conditioned)).item())
            target_peak = 10.0 ** (-1.5 / 20.0)
            if peak > target_peak and peak > 1e-12:
                conditioned = conditioned * (target_peak / peak)

            return np.asarray(conditioned.detach().cpu().numpy(), dtype=np.float64)
    except Exception as exc:
        _log_progress(
            "synthesis",
            f"CUDA tensor conditioning fallback to CPU DSP ({type(exc).__name__}).",
        )
        return None


def _run_club_dsp_remix_conditioning(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    request: SynthesisRequest,
    conditioning: Mapping[str, Any],
) -> np.ndarray:
    """Tempo/swing/genre club DSP conditioning fallback when neural weights are warming up.

    Strictly avoids `pedalboard.HighpassFilter` and `pedalboard.Limiter` per AGENTS.md.
    Uses 28 Hz 4th-order Butterworth/LR4 zero-phase HPF, <130 Hz M/S mono sub preservation,
    and gentle tempo/swing-locked rhythmic club shaping preserving dynamics and headroom.
    """
    split = _prepare_band_split_for_club_remix(stereo, sample_rate, request=request)
    if split is None:
        working = np.asarray(stereo, dtype=np.float64)
        return np.column_stack([working, working]) if working.ndim == 1 else working

    _working, low_mono, high_l, high_r = split
    n_samples = low_mono.shape[0]

    # 3. Tempo/swing-conditioned rhythmic pump & subtle harmonic warmth on upper band
    bpm = max(90.0, min(180.0, float(conditioning.get("bpm") or 132.0)))
    swing_pct = max(45.0, min(75.0, float(conditioning.get("swing_ratio_pct") or 58.0)))
    cover_strength = max(0.15, min(0.95, float(request.cover_strength)))

    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    beat_hz = bpm / 60.0
    swing_phase = (swing_pct - 50.0) / 50.0 * np.pi * 0.35
    groove_depth = 0.04 + 0.06 * cover_strength
    groove_env = 1.0 - groove_depth * (
        0.5 * (1.0 - np.cos(2.0 * np.pi * beat_hz * t + swing_phase))
    )

    mid = 0.5 * (high_l + high_r)
    side = 0.5 * (high_l - high_r)
    side_width = 1.0 + 0.12 * cover_strength
    drive = 1.0 + 0.18 * cover_strength
    shaped_mid = (np.tanh(mid * drive) / np.tanh(drive)) * groove_env
    shaped_side = side * side_width * groove_env

    out_l = low_mono + shaped_mid + shaped_side
    out_r = low_mono + shaped_mid - shaped_side
    conditioned = np.column_stack([out_l, out_r])

    # 4. Safe -1.5 dBFS headroom normalization for downstream club_midside_master
    peak = float(np.max(np.abs(conditioned)))
    target_peak = 10.0 ** (-1.5 / 20.0)
    if peak > target_peak and peak > 1e-12:
        conditioned = conditioned * (target_peak / peak)

    return np.asarray(conditioned, dtype=np.float64)


def execute_modal_synthesis(
    synthesis_request: Mapping[str, Any],
    *,
    b2_source_key: str,
    b2_output_key: str,
    b2_config: Mapping[str, str] | None = None,
    conditioning: Mapping[str, Any] | None = None,
    engine: str | None = None,
    retake_at_sec: float | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    volume: Any = None,
    weight_init_budget_sec: float = MODAL_COLD_WEIGHT_INIT_BUDGET_SEC,
    neural_runner: Callable[[], tuple[bool, str | None]] | None = None,
) -> dict[str, Any]:
    """Download source from B2, run selected engine (with 90s cold init guard), upload to B2."""
    total_start = time.monotonic()
    validated_req = SynthesisRequest.model_validate(dict(synthesis_request))
    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    cond_dict = dict(conditioning or {})
    resolved_engine = _resolve_modal_engine(validated_req, cond_dict, engine)
    resolved_retake_sec = _normalize_retake_at_sec(
        retake_at_sec if retake_at_sec is not None else cond_dict.get("retake_at_sec")
    )

    gpu_type, compute_tier = _detect_gpu_runtime()
    _log_progress(
        "start",
        f"engine={resolved_engine} stage={validated_req.stage} gpu={gpu_type} "
        f"tier={compute_tier} duration_sec={validated_req.duration_sec} "
        f"retake_at_sec={resolved_retake_sec} init_budget_sec={weight_init_budget_sec:g}",
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-modal-"))
    try:
        source_name = Path(b2_source_key).name or "source.wav"
        local_source = tmp_dir / source_name

        dl_start = time.monotonic()
        _log_progress("b2_download", f"Downloading '{b2_source_key}' from B2 staging.")
        b2_client.download_file(b2_source_key, local_source)
        dl_bytes = local_source.stat().st_size if local_source.is_file() else 0
        _log_progress(
            "b2_download",
            f"Downloaded {dl_bytes} bytes in {time.monotonic() - dl_start:.2f}s.",
        )

        decode_start = time.monotonic()
        decoded_wav = tmp_dir / "source_48k.wav"
        stereo, sample_rate = _decode_source_to_48k_stereo(local_source, decoded_wav)
        if not decoded_wav.is_file():
            sf.write(str(decoded_wav), stereo, sample_rate, subtype="PCM_24", format="WAV")
        _log_progress(
            "decode",
            f"Decoded {stereo.shape[0]} samples @ {sample_rate}Hz in "
            f"{time.monotonic() - decode_start:.2f}s.",
        )

        cache_before = _snapshot_cache_state(resolved_cache_dir)
        _log_progress(
            "model_cache",
            f"Checking model cache mount '{resolved_cache_dir}' for engine='{resolved_engine}' "
            f"(files={cache_before[0]}, bytes={cache_before[1]}).",
        )

        synth_start = time.monotonic()
        output_wav = tmp_dir / "synthesized_remix.wav"

        def _default_neural_call() -> tuple[bool, str | None]:
            return _try_run_ace_step_15_xl_gpu(
                validated_req,
                source_wav_path=decoded_wav,
                output_wav_path=output_wav,
                conditioning=cond_dict,
                cache_dir=resolved_cache_dir,
                resolved_engine=resolved_engine,
                retake_at_sec=resolved_retake_sec,
            )

        used_neural, fallback_reason = _run_neural_engine_with_budget(
            budget_sec=weight_init_budget_sec,
            runner_fn=neural_runner if neural_runner is not None else _default_neural_call,
        )

        cache_after = _snapshot_cache_state(resolved_cache_dir)
        volume_committed = _commit_volume_if_updated(volume, cache_before, cache_after)

        if used_neural and output_wav.is_file() and output_wav.stat().st_size > 0:
            model_mode = (
                "ace_music_v1_flash_gpu"
                if resolved_engine == "ace_music_v1_flash"
                else "ace_step_15_xl_gpu"
            )
            out_info = sf.info(str(output_wav))
            out_sr = int(out_info.samplerate)
            duration_sec = round(float(out_info.duration), 3)
            fallback_reason = None
        else:
            gpu_conditioned = _try_run_torch_gpu_club_remix_conditioning(
                stereo,
                sample_rate,
                request=validated_req,
                conditioning=cond_dict,
            )
            if gpu_conditioned is not None:
                conditioned = gpu_conditioned
                model_mode = (
                    "torch_cuda_ace_music_v1_flash_fallback"
                    if resolved_engine == "ace_music_v1_flash"
                    else "torch_cuda_club_remix_warmup_fallback"
                )
            else:
                conditioned = _run_club_dsp_remix_conditioning(
                    stereo,
                    sample_rate,
                    request=validated_req,
                    conditioning=cond_dict,
                )
                model_mode = (
                    "dsp_ace_music_v1_flash_fallback"
                    if resolved_engine == "ace_music_v1_flash"
                    else "dsp_club_conditioning_warmup_fallback"
                )
            if resolved_retake_sec is not None:
                conditioned = _splice_retake_audio(
                    stereo,
                    conditioned,
                    sample_rate,
                    resolved_retake_sec,
                )
            sf.write(str(output_wav), conditioned, sample_rate, subtype="PCM_24", format="WAV")
            out_sr = sample_rate
            duration_sec = round(float(conditioned.shape[0]) / float(sample_rate), 3)

        _log_progress(
            "synthesis",
            f"Completed synthesis engine={resolved_engine} mode={model_mode} sr={out_sr}Hz "
            f"duration={duration_sec:.2f}s in {time.monotonic() - synth_start:.2f}s.",
        )

        ul_start = time.monotonic()
        _log_progress("b2_upload", f"Uploading synthesized WAV to '{b2_output_key}'.")
        uploaded_key = b2_client.upload_file(
            output_wav,
            b2_output_key,
            content_type="audio/wav",
            metadata={
                "engine_used": resolved_engine,
                "gpu_type": gpu_type,
                "model_mode": model_mode,
            },
        )
        ul_bytes = output_wav.stat().st_size if output_wav.is_file() else 0
        total_elapsed = round(time.monotonic() - total_start, 3)
        _log_progress(
            "b2_upload",
            f"Uploaded {ul_bytes} bytes in {time.monotonic() - ul_start:.2f}s "
            f"(total={total_elapsed:.2f}s).",
        )
        return {
            "engine_used": resolved_engine,
            "gpu_type": gpu_type,
            "compute_tier": compute_tier,
            "duration_sec": duration_sec,
            "b2_output_key": uploaded_key,
            "model_mode": model_mode,
            "fallback_reason": fallback_reason,
            "retake_at_sec": resolved_retake_sec,
            "sample_rate": out_sr,
            "cache_mount": str(resolved_cache_dir),
            "volume_committed": volume_committed,
            "elapsed_sec": total_elapsed,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _normalize_separation_mode(separation_mode: str) -> str:
    cleaned = (separation_mode or "four_stem").strip().lower()
    if cleaned not in MODAL_SEPARATION_MODES:
        raise ValueError(
            f"Unsupported separation_mode '{separation_mode}'; "
            f"expected one of {MODAL_SEPARATION_MODES}"
        )
    return cleaned


def _dsp_midside_stem_separation_fallback(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    separation_mode: str,
    out_dir: Path,
) -> dict[str, Path]:
    """Deterministic Mid/Side + Butterworth stem separation fallback (zero pedalboard HPF)."""
    working = np.asarray(stereo, dtype=np.float64)
    if working.ndim == 1:
        working = np.column_stack([working, working])
    if working.shape[0] < 32:
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals_p = out_dir / "vocals.wav"
        inst_p = out_dir / "instrumental.wav"
        sf.write(str(vocals_p), working * 0.25, sample_rate, subtype="PCM_24", format="WAV")
        sf.write(str(inst_p), working * 0.75, sample_rate, subtype="PCM_24", format="WAV")
        return {"vocals": vocals_p, "instrumental": inst_p}

    nyquist = 0.5 * float(sample_rate)
    mid = 0.5 * (working[:, 0] + working[:, 1])
    side = 0.5 * (working[:, 0] - working[:, 1])

    # Extract center vocal presence band (220 Hz .. 6.5 kHz) via zero-phase Butterworth bandpass
    low_v = min(0.92, max(0.002, 220.0 / nyquist))
    high_v = min(0.96, max(low_v + 0.02, 6500.0 / nyquist))
    sos_vocal = signal.butter(2, [low_v, high_v], btype="bandpass", output="sos")
    vocal_mono = signal.sosfiltfilt(sos_vocal, mid) * 0.72
    vocals = np.column_stack([vocal_mono, vocal_mono])

    # Clean instrumental removes center vocal presence while retaining mono sub + stereo sides
    inst_mid = mid - vocal_mono
    side_scale = 0.85 if separation_mode == "dereverb_clean_inst" else 1.0
    inst_l = inst_mid + (side * side_scale)
    inst_r = inst_mid - (side * side_scale)
    instrumental = np.column_stack([inst_l, inst_r])

    def _safe_norm(arr: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        ceil = 10.0 ** (-1.0 / 20.0)
        if peak > ceil and peak > 1e-12:
            return np.asarray(arr * (ceil / peak), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_paths: dict[str, Path] = {}
    vocals_path = out_dir / "vocals.wav"
    inst_path = out_dir / "instrumental.wav"
    sf.write(str(vocals_path), _safe_norm(vocals), sample_rate, subtype="PCM_24", format="WAV")
    sf.write(str(inst_path), _safe_norm(instrumental), sample_rate, subtype="PCM_24", format="WAV")
    stem_paths["vocals"] = vocals_path
    stem_paths["instrumental"] = inst_path

    if separation_mode == "four_stem":
        bass_cut = min(0.90, max(0.002, 160.0 / nyquist))
        sos_bass = signal.butter(2, bass_cut, btype="lowpass", output="sos")
        bass_mono = signal.sosfiltfilt(sos_bass, inst_mid)
        bass = np.column_stack([bass_mono, bass_mono])

        non_bass = instrumental - bass
        # Simple high-pass transient proxy for drums vs remaining harmonic `other`
        drum_cut = min(0.92, max(0.005, 180.0 / nyquist))
        sos_drum_hp = signal.butter(2, drum_cut, btype="highpass", output="sos")
        drum_l = signal.sosfiltfilt(sos_drum_hp, non_bass[:, 0])
        drum_r = signal.sosfiltfilt(sos_drum_hp, non_bass[:, 1])
        # Emulate percussive/harmonic split cleanly via short moving average envelope
        drums = np.column_stack([drum_l, drum_r]) * 0.55
        other = non_bass - drums

        bass_path = out_dir / "bass.wav"
        drums_path = out_dir / "drums.wav"
        other_path = out_dir / "other.wav"
        sf.write(str(bass_path), _safe_norm(bass), sample_rate, subtype="PCM_24", format="WAV")
        sf.write(str(drums_path), _safe_norm(drums), sample_rate, subtype="PCM_24", format="WAV")
        sf.write(str(other_path), _safe_norm(other), sample_rate, subtype="PCM_24", format="WAV")
        stem_paths["bass"] = bass_path
        stem_paths["drums"] = drums_path
        stem_paths["other"] = other_path

    return stem_paths


def _try_run_roformer_separator(
    source_wav_path: Path,
    *,
    separation_mode: str,
    out_dir: Path,
    cache_dir: Path,
) -> tuple[dict[str, Path] | None, str | None]:
    """Run `audio_separator.separator.Separator` BS-RoFormer when installed and GPU/models ready."""
    try:
        sep_mod: Any = importlib.import_module("audio_separator.separator")
        separator_cls: Any = getattr(sep_mod, "Separator", None)
        if separator_cls is None:
            return None, "audio_separator_class_missing"
    except Exception:
        return None, "audio_separator_not_installed"

    model_dir = cache_dir / "roformer"
    model_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / "roformer_raw"
    raw_out.mkdir(parents=True, exist_ok=True)

    try:
        separator = separator_cls(
            model_file_dir=str(model_dir),
            output_dir=str(raw_out),
            output_format="WAV",
            sample_rate=48000,
        )
        separator.load_model(model_filename=MODAL_ROFORMER_VOCAL_CKPT)
        outputs = separator.separate(str(source_wav_path))
        stem_files: dict[str, Path] = {}
        for item in outputs or []:
            candidate = Path(str(item))
            if not candidate.is_absolute():
                candidate = raw_out / candidate
            if not candidate.is_file():
                continue
            lower_name = candidate.name.lower()
            if "vocal" in lower_name:
                target = out_dir / "vocals.wav"
                shutil.copy2(candidate, target)
                stem_files["vocals"] = target
            elif "inst" in lower_name or "no_vocal" in lower_name:
                target = out_dir / "instrumental.wav"
                shutil.copy2(candidate, target)
                stem_files["instrumental"] = target

        if (
            separation_mode == "dereverb_clean_inst"
            and "instrumental" in stem_files
            and (model_dir / MODAL_ROFORMER_DEREVERB_CKPT).is_file()
        ):
            dereverb_out = out_dir / "roformer_dereverb"
            dereverb_out.mkdir(parents=True, exist_ok=True)
            dereverb_sep = separator_cls(
                model_file_dir=str(model_dir),
                output_dir=str(dereverb_out),
                output_format="WAV",
                sample_rate=48000,
            )
            dereverb_sep.load_model(model_filename=MODAL_ROFORMER_DEREVERB_CKPT)
            dv_files = dereverb_sep.separate(str(stem_files["instrumental"]))
            for dv in dv_files or []:
                dv_path = Path(str(dv))
                if not dv_path.is_absolute():
                    dv_path = dereverb_out / dv_path
                if dv_path.is_file() and (
                    "noreverb" in dv_path.name.lower() or "dry" in dv_path.name.lower()
                ):
                    shutil.copy2(dv_path, stem_files["instrumental"])
                    break

        if "instrumental" in stem_files and "vocals" in stem_files:
            if separation_mode == "four_stem":
                # Derive bass/drums/other cleanly from RoFormer instrumental when 4-stem requested
                inst_audio, inst_sr = sf.read(
                    str(stem_files["instrumental"]), dtype="float64", always_2d=True
                )
                extra_dir = out_dir / "four_stem_sub"
                extra = _dsp_midside_stem_separation_fallback(
                    inst_audio,
                    int(inst_sr),
                    separation_mode="four_stem",
                    out_dir=extra_dir,
                )
                for key in ("bass", "drums", "other"):
                    if key in extra and extra[key].is_file():
                        dest = out_dir / f"{key}.wav"
                        shutil.copy2(extra[key], dest)
                        stem_files[key] = dest
            return stem_files, None
        return None, "roformer_incomplete_outputs"
    except Exception as exc:
        _log_progress(
            "roformer",
            f"BS-RoFormer separation fell back to DSP Mid/Side ({type(exc).__name__}).",
        )
        return None, f"roformer_error:{type(exc).__name__}"


def execute_modal_stem_separation(
    *,
    b2_source_key: str,
    b2_output_prefix: str,
    separation_mode: str = "four_stem",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    volume: Any = None,
    separator_runner: Callable[[Path, str, Path, Path], tuple[dict[str, Path] | None, str | None]]
    | None = None,
) -> dict[str, Any]:
    """Download track from B2, run BS-RoFormer (or Mid/Side fallback), upload stems + ZIP to B2."""
    total_start = time.monotonic()
    mode = _normalize_separation_mode(separation_mode)
    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    clean_prefix = b2_output_prefix.strip().strip("/") or "stems/output"
    gpu_type, compute_tier = _detect_gpu_runtime()

    _log_progress(
        "roformer_start",
        f"separation_mode={mode} gpu={gpu_type} prefix={clean_prefix}",
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-roformer-"))
    try:
        source_name = Path(b2_source_key).name or "source.wav"
        local_source = tmp_dir / source_name
        b2_client.download_file(b2_source_key, local_source)

        decoded_wav = tmp_dir / "source_48k.wav"
        stereo, sample_rate = _decode_source_to_48k_stereo(local_source, decoded_wav)
        if not decoded_wav.is_file():
            sf.write(str(decoded_wav), stereo, sample_rate, subtype="PCM_24", format="WAV")
        duration_sec = round(float(stereo.shape[0]) / float(sample_rate), 3)

        stems_dir = tmp_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        cache_before = _snapshot_cache_state(resolved_cache_dir)

        if separator_runner is not None:
            neural_stems, fallback_reason = separator_runner(
                decoded_wav, mode, stems_dir, resolved_cache_dir
            )
        else:
            neural_stems, fallback_reason = _try_run_roformer_separator(
                decoded_wav,
                separation_mode=mode,
                out_dir=stems_dir,
                cache_dir=resolved_cache_dir,
            )
        cache_after = _snapshot_cache_state(resolved_cache_dir)
        volume_committed = _commit_volume_if_updated(volume, cache_before, cache_after)

        if neural_stems and "instrumental" in neural_stems:
            stem_files = neural_stems
            model_mode = (
                "bs_roformer_dereverb_gpu" if mode == "dereverb_clean_inst" else "bs_roformer_gpu"
            )
            fallback_reason = None
        else:
            stem_files = _dsp_midside_stem_separation_fallback(
                stereo,
                sample_rate,
                separation_mode=mode,
                out_dir=stems_dir,
            )
            model_mode = (
                "dsp_midside_dereverb_fallback"
                if mode == "dereverb_clean_inst"
                else "dsp_midside_roformer_fallback"
            )

        # Bundle all separated stems into stems.zip
        zip_path = tmp_dir / "stems.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem_label, stem_path in sorted(stem_files.items()):
                if stem_path.is_file():
                    zf.write(stem_path, arcname=f"{stem_label}.wav")

        stems_b2_keys: dict[str, str] = {}
        for stem_label, stem_path in sorted(stem_files.items()):
            if stem_path.is_file():
                key = f"{clean_prefix}/{stem_label}.wav"
                uploaded = b2_client.upload_file(
                    stem_path,
                    key,
                    content_type="audio/wav",
                    metadata={
                        "engine_used": "stem_lab_roformer",
                        "separation_mode": mode,
                        "stem": stem_label,
                        "model_mode": model_mode,
                    },
                )
                stems_b2_keys[stem_label] = uploaded

        stems_zip_key = b2_client.upload_file(
            zip_path,
            f"{clean_prefix}/stems.zip",
            content_type="application/zip",
            metadata={
                "engine_used": "stem_lab_roformer",
                "separation_mode": mode,
                "model_mode": model_mode,
            },
        )
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "roformer_done",
            f"mode={model_mode} stems={sorted(stems_b2_keys)} elapsed={elapsed_sec:.2f}s",
        )
        return {
            "engine_used": "stem_lab_roformer",
            "separation_mode": mode,
            "stems_b2_keys": stems_b2_keys,
            "stems_zip_b2_key": stems_zip_key,
            "clean_instrumental_b2_key": stems_b2_keys.get("instrumental", ""),
            "vocals_b2_key": stems_b2_keys.get("vocals", ""),
            "model_mode": model_mode,
            "fallback_reason": fallback_reason,
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "gpu_type": gpu_type,
            "compute_tier": compute_tier,
            "cache_mount": str(resolved_cache_dir),
            "volume_committed": volume_committed,
            "elapsed_sec": elapsed_sec,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _dsp_spectral_bridge_inpaint(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    target_genre: str,
) -> np.ndarray:
    """Deterministic masked inpaint preserving audio outside [start, end] with smooth fades."""
    orig = np.asarray(stereo, dtype=np.float64)
    if orig.ndim == 1:
        orig = np.column_stack([orig, orig])
    total = orig.shape[0]
    if total == 0:
        return orig.copy()

    start_idx = max(0, min(total, round(inpaint_start_sec * float(sample_rate))))
    end_idx = max(start_idx, min(total, round(inpaint_end_sec * float(sample_rate))))
    seg_len = end_idx - start_idx
    if seg_len <= 0:
        return orig.copy()

    genre_bpm = {
        "uk_garage": 132.0,
        "speed_garage": 135.0,
        "bassline": 138.0,
        "tech_house": 128.0,
    }.get(target_genre, 132.0)

    # Synthesize harmonic/spectral bridge from segment + gentle club pulse with mono sub
    source_seg = orig[start_idx:end_idx].copy()
    t = np.arange(seg_len, dtype=np.float64) / float(sample_rate)
    beat_hz = genre_bpm / 60.0
    pulse = 0.85 + 0.15 * np.sin(2.0 * np.pi * beat_hz * t)

    nyquist = 0.5 * float(sample_rate)
    if seg_len >= 32 and nyquist > 200.0:
        xover = min(0.92, 130.0 / nyquist)
        sos_lp = signal.butter(2, xover, btype="lowpass", output="sos")
        sos_hp = signal.butter(2, xover, btype="highpass", output="sos")
        sub_mono = signal.sosfiltfilt(sos_lp, 0.5 * (source_seg[:, 0] + source_seg[:, 1]))
        hi_l = signal.sosfiltfilt(sos_hp, source_seg[:, 0])
        hi_r = signal.sosfiltfilt(sos_hp, source_seg[:, 1])
        # Subtle warm fill + mirrored stereo sweep inside the masked window
        fill_l = sub_mono + (np.tanh(hi_l * 1.35) / np.tanh(1.35)) * pulse
        fill_r = sub_mono + (np.tanh(hi_r * 1.35) / np.tanh(1.35)) * pulse
        inpainted_seg = np.column_stack([fill_l, fill_r])
    else:
        inpainted_seg = source_seg * pulse[:, None]

    # Add gentle harmonic bridge shimmer (kept low so headroom stays safe)
    rms = float(np.sqrt(np.mean(source_seg**2))) if source_seg.size else 0.05
    bridge_amp = min(0.12, max(0.02, rms * 0.28))
    shimmer_l = bridge_amp * np.sin(2.0 * np.pi * 220.0 * t) * pulse
    shimmer_r = bridge_amp * np.sin(2.0 * np.pi * 330.0 * t) * pulse
    inpainted_seg = inpainted_seg + np.column_stack([shimmer_l, shimmer_r])

    out = orig.copy()
    out[start_idx:end_idx] = inpainted_seg

    # Smooth 25 ms equal-power crossfades strictly inside the masked boundary edges
    fade_len = min(round(0.025 * float(sample_rate)), seg_len // 2)
    if fade_len > 1:
        ramp_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)[:, None]
        ramp_out = 1.0 - ramp_in
        out[start_idx : start_idx + fade_len] = (
            orig[start_idx : start_idx + fade_len] * (1.0 - ramp_in)
            + inpainted_seg[:fade_len] * ramp_in
        )
        out[end_idx - fade_len : end_idx] = inpainted_seg[seg_len - fade_len :] * ramp_out + orig[
            end_idx - fade_len : end_idx
        ] * (1.0 - ramp_out)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    target_peak = 10.0 ** (-1.5 / 20.0)
    if peak > target_peak and peak > 1e-12:
        out = out * (target_peak / peak)
    return out


def _try_run_stable_audio_inpaint_gpu(
    source_wav_path: Path,
    output_wav_path: Path,
    *,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    creative_prompt: str,
    target_genre: str,
    cache_dir: Path,
    hf_token: str | None = None,
) -> tuple[bool, str | None]:
    """Run cached Stable Audio 3 diffusers inpainting when weights & CUDA are available."""
    try:
        torch_mod: Any = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            return False, "cuda_unavailable"
    except Exception:
        return False, "torch_unavailable"

    model_dir = cache_dir / "stable-audio-3"
    if not model_dir.is_dir() or not any(model_dir.iterdir()):
        token_note = "hf_token_set" if (hf_token or os.environ.get("HF_TOKEN")) else "no_hf_token"
        _log_progress(
            "stable_audio_inpaint",
            f"No cached Stable Audio 3 weights at '{model_dir}' ({token_note}); "
            "using deterministic spectral bridge fallback.",
        )
        return False, "weights_not_cached"

    try:
        diffusers_mod: Any = importlib.import_module("diffusers")
        pipe_cls: Any = getattr(diffusers_mod, "StableAudioPipeline", None)
        if pipe_cls is None:
            return False, "stable_audio_pipeline_missing"
        pipe = pipe_cls.from_pretrained(
            str(model_dir),
            torch_dtype=torch_mod.float16,
            token=hf_token or os.environ.get("HF_TOKEN") or None,
        ).to("cuda")
        prompt = creative_prompt.strip() or f"{target_genre.replace('_', ' ')} club fill transition"
        duration = max(1.0, inpaint_end_sec - inpaint_start_sec)
        result = pipe(prompt=prompt, audio_end_in_s=float(duration), num_inference_steps=30)
        audios = getattr(result, "audios", None)
        if audios is None or len(audios) == 0:
            return False, "empty_stable_audio_output"
        generated = np.asarray(audios[0].T.float().cpu().numpy(), dtype=np.float64)
        orig, sr = sf.read(str(source_wav_path), dtype="float64", always_2d=True)
        out = orig.copy()
        s_idx = max(0, min(out.shape[0], round(inpaint_start_sec * sr)))
        e_idx = max(s_idx, min(out.shape[0], round(inpaint_end_sec * sr)))
        span = e_idx - s_idx
        if span > 0 and generated.shape[0] > 0:
            if generated.ndim == 1:
                generated = np.column_stack([generated, generated])
            rep = generated[:span]
            if rep.shape[0] < span:
                pad = np.zeros((span - rep.shape[0], 2), dtype=np.float64)
                rep = np.vstack([rep, pad])
            out[s_idx:e_idx] = rep
        sf.write(str(output_wav_path), out, sr, subtype="PCM_24", format="WAV")
        return True, None
    except Exception as exc:
        _log_progress(
            "stable_audio_inpaint",
            f"Stable Audio 3 GPU inpaint fell back to DSP spectral bridge ({type(exc).__name__}).",
        )
        return False, f"stable_audio_error:{type(exc).__name__}"


def execute_modal_inpaint(
    *,
    b2_source_key: str,
    b2_output_key: str,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    creative_prompt: str = "",
    target_genre: str = "uk_garage",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    volume: Any = None,
    hf_token: str | None = None,
    inpaint_runner: Callable[[Path, Path], tuple[bool, str | None]] | None = None,
) -> dict[str, Any]:
    """Download track from B2, run masked bar-accurate inpainting, upload 48kHz WAV to B2."""
    total_start = time.monotonic()
    start_s = float(inpaint_start_sec)
    end_s = float(inpaint_end_sec)
    if not (np.isfinite(start_s) and np.isfinite(end_s)) or start_s < 0.0 or start_s >= end_s:
        raise ValueError(
            f"Invalid inpaint window: require 0 <= inpaint_start_sec < inpaint_end_sec "
            f"(got start={start_s}, end={end_s})"
        )

    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    gpu_type, compute_tier = _detect_gpu_runtime()

    _log_progress(
        "inpaint_start",
        f"window=[{start_s:.2f}s, {end_s:.2f}s] genre={target_genre} gpu={gpu_type}",
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-inpaint-"))
    try:
        source_name = Path(b2_source_key).name or "source.wav"
        local_source = tmp_dir / source_name
        b2_client.download_file(b2_source_key, local_source)

        decoded_wav = tmp_dir / "source_48k.wav"
        stereo, sample_rate = _decode_source_to_48k_stereo(local_source, decoded_wav)
        if not decoded_wav.is_file():
            sf.write(str(decoded_wav), stereo, sample_rate, subtype="PCM_24", format="WAV")

        output_wav = tmp_dir / "inpainted_48k.wav"
        cache_before = _snapshot_cache_state(resolved_cache_dir)

        if inpaint_runner is not None:
            used_neural, fallback_reason = inpaint_runner(decoded_wav, output_wav)
        else:
            used_neural, fallback_reason = _try_run_stable_audio_inpaint_gpu(
                decoded_wav,
                output_wav,
                inpaint_start_sec=start_s,
                inpaint_end_sec=end_s,
                creative_prompt=creative_prompt,
                target_genre=target_genre,
                cache_dir=resolved_cache_dir,
                hf_token=hf_token,
            )

        cache_after = _snapshot_cache_state(resolved_cache_dir)
        volume_committed = _commit_volume_if_updated(volume, cache_before, cache_after)

        if used_neural and output_wav.is_file() and output_wav.stat().st_size > 0:
            model_mode = "stable_audio_3_gpu"
            out_info = sf.info(str(output_wav))
            out_sr = int(out_info.samplerate)
            duration_sec = round(float(out_info.duration), 3)
            fallback_reason = None
        else:
            bridged = _dsp_spectral_bridge_inpaint(
                stereo,
                sample_rate,
                inpaint_start_sec=start_s,
                inpaint_end_sec=end_s,
                target_genre=target_genre,
            )
            sf.write(str(output_wav), bridged, sample_rate, subtype="PCM_24", format="WAV")
            out_sr = sample_rate
            duration_sec = round(float(bridged.shape[0]) / float(sample_rate), 3)
            model_mode = "dsp_spectral_bridge_inpaint_fallback"

        uploaded_key = b2_client.upload_file(
            output_wav,
            b2_output_key,
            content_type="audio/wav",
            metadata={
                "engine_used": "stable_audio_3_inpaint",
                "inpaint_start_sec": f"{start_s:g}",
                "inpaint_end_sec": f"{end_s:g}",
                "model_mode": model_mode,
            },
        )
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "inpaint_done",
            f"mode={model_mode} window=[{start_s:.2f}s, {end_s:.2f}s] elapsed={elapsed_sec:.2f}s",
        )
        return {
            "engine_used": "stable_audio_3_inpaint",
            "inpaint_start_sec": round(start_s, 3),
            "inpaint_end_sec": round(end_s, 3),
            "b2_output_key": uploaded_key,
            "model_mode": model_mode,
            "fallback_reason": fallback_reason,
            "duration_sec": duration_sec,
            "sample_rate": out_sr,
            "gpu_type": gpu_type,
            "compute_tier": compute_tier,
            "cache_mount": str(resolved_cache_dir),
            "volume_committed": volume_committed,
            "elapsed_sec": elapsed_sec,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_DEPLOY_SPEC = build_modal_deploy_spec()
_SURGERY_DEPLOY_SPEC = build_modal_surgery_deploy_spec()


def _build_modal_surgery_image() -> Any:
    """Build isolated Pass 4 GPU image (`surgery_image`) without altering cached synth layers."""
    if modal is None:  # pragma: no cover - CPU/hub environment without `modal`
        return None

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(*MODAL_SURGERY_APT_PACKAGES)
        .pip_install(*MODAL_SURGERY_PIP_PACKAGES)
        .add_local_python_source("packages")
    )
    config_dir = DEFAULT_COMPUTE_POLICY_PATH.parent
    if config_dir.is_dir():
        image = image.add_local_dir(config_dir, remote_path="/root/config")
    elif DEFAULT_COMPUTE_POLICY_PATH.is_file():
        image = image.add_local_file(
            DEFAULT_COMPUTE_POLICY_PATH,
            remote_path="/root/config/compute_policy.yaml",
        )
    return image


def _build_modal_runtime_objects() -> tuple[Any, Any, Any]:
    """Construct deployable Modal App, Volume v2, and Image when `modal` SDK is installed."""
    if modal is None:  # pragma: no cover - CPU/hub environment without `modal`
        return None, None, None

    modal_app = modal.App(MODAL_APP_NAME)
    volume_v2 = modal.Volume.from_name(
        MODAL_MODELS_VOLUME_NAME,
        create_if_missing=True,
        version=2,
    )
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "rubberband-cli", "libsndfile1")
        .pip_install(*MODAL_BASE_PIP_PACKAGES)
        .pip_install(*MODAL_EXTRA_PIP_PACKAGES)
        .add_local_python_source("packages")
    )
    config_dir = DEFAULT_COMPUTE_POLICY_PATH.parent
    if config_dir.is_dir():
        image = image.add_local_dir(config_dir, remote_path="/root/config")
    elif DEFAULT_COMPUTE_POLICY_PATH.is_file():
        image = image.add_local_file(
            DEFAULT_COMPUTE_POLICY_PATH,
            remote_path="/root/config/compute_policy.yaml",
        )

    return modal_app, volume_v2, image


def _synthesize_remix_entrypoint(
    synthesis_request: dict[str, Any],
    b2_source_key: str,
    b2_output_key: str,
    b2_config: dict[str, str] | None = None,
    conditioning: dict[str, Any] | None = None,
    engine: str | None = None,
    retake_at_sec: float | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for ACE-Music v1 Flash / ACE-Step 1.5 XL / club DSP."""
    return execute_modal_synthesis(
        synthesis_request,
        b2_source_key=b2_source_key,
        b2_output_key=b2_output_key,
        b2_config=b2_config,
        conditioning=conditioning,
        engine=engine,
        retake_at_sec=retake_at_sec,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
    )


def _separate_stems_roformer_entrypoint(
    b2_source_key: str,
    b2_output_prefix: str,
    separation_mode: str = "four_stem",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for Pass 4 BS-RoFormer stem separation."""
    return execute_modal_stem_separation(
        b2_source_key=b2_source_key,
        b2_output_prefix=b2_output_prefix,
        separation_mode=separation_mode,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
    )


def _inpaint_stable_audio_entrypoint(
    b2_source_key: str,
    b2_output_key: str,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    creative_prompt: str = "",
    target_genre: str = "uk_garage",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for Pass 4 Stable Audio 3 masked inpainting."""
    return execute_modal_inpaint(
        b2_source_key=b2_source_key,
        b2_output_key=b2_output_key,
        inpaint_start_sec=inpaint_start_sec,
        inpaint_end_sec=inpaint_end_sec,
        creative_prompt=creative_prompt,
        target_genre=target_genre,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
    )


class _AudioSurgerySnapshotWorkerImpl:
    """Memory-snapshot-ready Modal worker class hydrating CPU modules/policy on snap=True."""

    def hydrate_cpu_snapshot(self) -> None:
        """Pre-warm non-GPU modules and $0 policy prior to Modal CPU memory snapshotting."""
        self.policy = load_modal_policy()
        self.cache_mount = Path(MODAL_MODELS_CACHE_MOUNT)

    def run_separate_stems(
        self,
        b2_source_key: str,
        b2_output_prefix: str,
        separation_mode: str = "four_stem",
        b2_config: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return _separate_stems_roformer_entrypoint(
            b2_source_key=b2_source_key,
            b2_output_prefix=b2_output_prefix,
            separation_mode=separation_mode,
            b2_config=b2_config,
        )

    def run_inpaint_stable_audio(
        self,
        b2_source_key: str,
        b2_output_key: str,
        inpaint_start_sec: float,
        inpaint_end_sec: float,
        creative_prompt: str = "",
        target_genre: str = "uk_garage",
        b2_config: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return _inpaint_stable_audio_entrypoint(
            b2_source_key=b2_source_key,
            b2_output_key=b2_output_key,
            inpaint_start_sec=inpaint_start_sec,
            inpaint_end_sec=inpaint_end_sec,
            creative_prompt=creative_prompt,
            target_genre=target_genre,
            b2_config=b2_config,
        )


app: Any
models_volume: Any
modal_image: Any
surgery_image: Any
synthesize_remix: Any
separate_stems_roformer: Any
inpaint_stable_audio: Any
AudioSurgeryWorker: Any

app, models_volume, modal_image = _build_modal_runtime_objects()
surgery_image = _build_modal_surgery_image()

if app is not None and models_volume is not None and modal_image is not None:
    synthesize_remix = app.function(
        name=MODAL_SYNTH_FUNCTION_NAME,
        image=modal_image,
        gpu=_DEPLOY_SPEC["gpu_preference"],
        scaledown_window=_DEPLOY_SPEC["scaledown_window"],
        max_containers=_DEPLOY_SPEC["max_containers"],
        volumes={_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_DEPLOY_SPEC["timeout"],
        startup_timeout=_DEPLOY_SPEC["startup_timeout"],
    )(_synthesize_remix_entrypoint)
else:  # pragma: no cover - CPU/hub fallback when `modal` SDK is absent
    synthesize_remix = _synthesize_remix_entrypoint

if (
    app is not None
    and models_volume is not None
    and surgery_image is not None
    and modal is not None
):
    separate_stems_roformer = app.function(
        name=MODAL_ROFORMER_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
        enable_memory_snapshot=_SURGERY_DEPLOY_SPEC["enable_memory_snapshot"],
    )(_separate_stems_roformer_entrypoint)

    inpaint_stable_audio = app.function(
        name=MODAL_INPAINT_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
        enable_memory_snapshot=_SURGERY_DEPLOY_SPEC["enable_memory_snapshot"],
    )(_inpaint_stable_audio_entrypoint)

    @app.cls(
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
        enable_memory_snapshot=_SURGERY_DEPLOY_SPEC["enable_memory_snapshot"],
    )
    class _ModalAudioSurgeryWorker(_AudioSurgerySnapshotWorkerImpl):
        @modal.enter(snap=True)  # type: ignore[untyped-decorator]
        def snap_enter(self) -> None:
            self.hydrate_cpu_snapshot()

        @modal.method()  # type: ignore[untyped-decorator]
        def separate_stems(
            self,
            b2_source_key: str,
            b2_output_prefix: str,
            separation_mode: str = "four_stem",
            b2_config: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            return self.run_separate_stems(
                b2_source_key=b2_source_key,
                b2_output_prefix=b2_output_prefix,
                separation_mode=separation_mode,
                b2_config=b2_config,
            )

        @modal.method()  # type: ignore[untyped-decorator]
        def inpaint_section(
            self,
            b2_source_key: str,
            b2_output_key: str,
            inpaint_start_sec: float,
            inpaint_end_sec: float,
            creative_prompt: str = "",
            target_genre: str = "uk_garage",
            b2_config: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            return self.run_inpaint_stable_audio(
                b2_source_key=b2_source_key,
                b2_output_key=b2_output_key,
                inpaint_start_sec=inpaint_start_sec,
                inpaint_end_sec=inpaint_end_sec,
                creative_prompt=creative_prompt,
                target_genre=target_genre,
                b2_config=b2_config,
            )

    AudioSurgeryWorker = _ModalAudioSurgeryWorker
else:  # pragma: no cover - CPU/hub fallback when `modal` SDK is absent
    separate_stems_roformer = _separate_stems_roformer_entrypoint
    inpaint_stable_audio = _inpaint_stable_audio_entrypoint
    AudioSurgeryWorker = _AudioSurgerySnapshotWorkerImpl
