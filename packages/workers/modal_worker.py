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
MODAL_MODELS_VOLUME_NAME = "audio-swarm-models-cache"
MODAL_MODELS_CACHE_MOUNT = "/models_cache"
MODAL_DEFAULT_TIMEOUT_SEC = 600
MODAL_STARTUP_TIMEOUT_SEC = 300
MODAL_COLD_WEIGHT_INIT_BUDGET_SEC = 90.0
MODAL_FFMPEG_TIMEOUT_SEC = 60
MODAL_SUPPORTED_ENGINES: tuple[str, ...] = (
    "ace_music_v1_flash",
    "magenta_rt3_layer",
    "ace_step_15_xl",
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "diffrhythm_plus",
    "stable_audio_sfx",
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


_DEPLOY_SPEC = build_modal_deploy_spec()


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


app: Any
models_volume: Any
modal_image: Any
synthesize_remix: Any

app, models_volume, modal_image = _build_modal_runtime_objects()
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
