"""Modal Starter ($30/mo free credit, $28 soft cap) serverless GPU worker & deployable app.

Safe to import in CPU/hub environments without `modal` or `torch` installed, and without
live Modal credentials configured.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]

from packages.contracts import SynthesisRequest
from packages.mcp_gdrive_byos.b2_staging import (
    DEFAULT_MODAL_STAGING_VOLUME,
    B2Config,
    B2StagingClient,
)


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Resolve `config/<filename>` by walking ancestors without fixed `parents[N]` indexing."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return Path("/root/config") / filename


DEFAULT_COMPUTE_POLICY_PATH = _resolve_config_path("compute_policy.yaml")
MODAL_APP_NAME = "audio-swarm-synth"
MODAL_SYNTH_FUNCTION_NAME = "synthesize_remix"
MODAL_ROFORMER_FUNCTION_NAME = "separate_stems_roformer"
MODAL_INPAINT_FUNCTION_NAME = "inpaint_stable_audio"
MODAL_WARMUP_FUNCTION_NAME = "warmup_model_weights"
MODAL_MODELS_VOLUME_NAME = "audio-swarm-models-cache"
MODAL_MODELS_CACHE_MOUNT = "/models_cache"
MODAL_DEFAULT_TIMEOUT_SEC = 600
MODAL_STARTUP_TIMEOUT_SEC = 300
MODAL_COLD_WEIGHT_INIT_BUDGET_SEC = 90.0
MODAL_NEURAL_INFERENCE_BUDGET_SEC = 540.0
MODAL_FFMPEG_TIMEOUT_SEC = 60
MODAL_STEMFX_FUNCTION_NAME = "apply_stemfx_transfer"
MODAL_LAVASR_FUNCTION_NAME = "restore_vocal_stem_lavasr"
MODAL_SHEETSAGE2_FUNCTION_NAME = "transcribe_audio_to_abc"
MODAL_CLAP2_FUNCTION_NAME = "score_clap2_similarity"
MODAL_CLAP2_BATCH_FUNCTION_NAME = "rank_candidates_clap2"
MODAL_CLAP2_EMBED_FUNCTION_NAME = "extract_clap2_embeddings"
MODAL_TRAIN_LORA_FUNCTION_NAME = "train_taste_lora"
MODAL_CLAP2_REPO = "laion/clap2-large-audioxl-s1B"
MODAL_CLAP2_LICENSE = "Apache-2.0"
MODAL_CLAP2_MAX_VRAM_GB = 2.8
MODAL_CLAP2_LICENSE_NOTICE = (
    "laion/clap2-large-audioxl-s1B (340.1M params, Apache-2.0) loaded via "
    "open_clip_torch>=4.2.1; resamples internally to 32 kHz mono with 30 s segment pooling. "
    "Avoids LAION-AI/clap2 training package (contains banned tensorflow/yt-dlp deps)."
)
MODAL_SEPARATION_MODES: tuple[str, ...] = (
    "vocals_inst",
    "four_stem",
    "dereverb_clean_inst",
    "subroformer_4stem_48k",
    "subroformer_eco_4stem_48k",
    "stem_fission_4stem",
    "stem_fission_large",
    "stem_fission_fast",
    "stem_fission_full_dereverb",
    "stem_fission_dereverb",
)
MODAL_ROFORMER_VOCAL_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODAL_ROFORMER_DEREVERB_CKPT = "deverb_bs_roformer_8_384dim_10depth.ckpt"
MODAL_HTDEMUCS_FT_CKPT = "htdemucs_ft.yaml"
MODAL_SUBROFORMER_REPO = "archimickey/SubRoformer"
MODAL_SUBROFORMER_LICENSE_NOTICE = (
    "archimickey/SubRoformer weights were trained on MUSDB18-HQ (upstream research dataset "
    "terms); review upstream dataset license terms before commercial release."
)
MODAL_SUBROFORMER_ECO_REPO = "AlbyteECO/SubRoformer-Eco"
MODAL_SUBROFORMER_ECO_LICENSE = "MIT"
MODAL_SUBROFORMER_ECO_MAX_VRAM_GB = 1.0
MODAL_SUBROFORMER_ECO_CKPT_FILENAME = "weights/subroformer_eco_final_v2.safetensors"
MODAL_SUBROFORMER_ECO_LICENSE_NOTICE = (
    "AlbyteECO/SubRoformer-Eco ('Ramen' Model Soup: 0.30 Base + 0.35 P2 + 0.35 3C, MIT license; "
    "0.92 GB peak VRAM, 48 kHz stereo 4-stem) was fine-tuned on CC-BY-4.0 datasets (VocalSet, "
    "GuitarSet, CSTR VCTK, Slakh2100). Inherits upstream archimickey/SubRoformer base weights "
    "pretrained on MUSDB18-HQ (+ internal tracks) — review upstream dataset terms before "
    "commercial release. Caveat: +4.69 dB Vocals / +2.09 dB 4-stem vs Base measured on CC-BY-4.0 "
    "suite, not yet benchmarked on MUSDB18-HQ test set; facebook/stem-fission remains #1 default."
)
MODAL_STEM_FISSION_REPO = "facebook/stem-fission"
MODAL_STEM_FISSION_LICENSE = "MIT"
MODAL_STEM_FISSION_GIT_REF = "c8c32fd"
MODAL_STEM_FISSION_MODELS: tuple[str, ...] = (
    "v1-Large",
    "v1-Small",
    "dereverb-v1-Large",
)
MODAL_STEM_FISSION_MAX_VRAM_GB = 7.0
MODAL_STEM_FISSION_LICENSE_NOTICE = (
    "facebook/stem-fission (Meta Platforms, Inc., arXiv:2612.27694) code, separator weights, "
    "and PupuM2D encoder weights are MIT-licensed; 14.97 dB avg cSDR on MUSDB18-HQ (14.48 dB "
    "joint museval; blind listening 3.89/5.0 vocals). Accepts arbitrary sample rate including "
    "48 kHz stereo (internal 44.1 kHz STFT + 24 kHz PupuM2D encoder; returns input sample rate)."
)
MODAL_ACE_STEP_XL_TURBO_REPO = "ACE-Music/acestep-v15-xl-turbo"
MODAL_ACE_STEP_XL_SFT_REPO = "ACE-Music/acestep-v15-xl-sft"
MODAL_ACE_STEP_XL_BASE_REPO = "ACE-Music/acestep-v15-xl-base"
MODAL_ACE_STEP_XL_SFT_LICENSE_NOTICE = (
    "ACE-Music/acestep-v15-xl-sft (MIT license; non-distilled 4B XL DiT with 36-50 step CFG "
    "+ APG guidance — eliminates 8-step turbo shimmer)."
)
MODAL_TUNEJURY_REPO = "TuneJury/tunejury"
MODAL_TUNEJURY_B1L_FILE = "B1L_clap2_large_audio_only.pt"
MODAL_TUNEJURY_LICENSE_NOTICE = (
    "TuneJury B1L CLAP2-Large audio-only preference head (Apache-2.0 weights + Apache-2.0 "
    "CLAP2-Large encoder; trained on open human preference pairs including SongEval CC-BY-NC-SA "
    "— used strictly as a ranking/selection critic, never synthesizes audio)."
)
MODAL_ACE_STEP_CORE_REPO = "ACE-Step/Ace-Step1.5"
MODAL_ACE_STEP_CORE_PATTERNS: tuple[str, ...] = (
    "vae/*",
    "vae/**",
    "Qwen3-Embedding-0.6B/*",
    "Qwen3-Embedding-0.6B/**",
)
MODAL_ACE_STEP_5HZ_LM_DIRNAME = "acestep-5Hz-lm-1.7B"
MODAL_ACE_STEP_5HZ_LM_PATTERNS: tuple[str, ...] = (
    "acestep-5Hz-lm-1.7B/*",
    "acestep-5Hz-lm-1.7B/**",
)
MODAL_ACE_STEP_5HZ_LM_4B_REPO = "ACE-Music/acestep-5Hz-lm-4B"
MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME = "acestep-5Hz-lm-4B"
MODAL_ACE_MUSIC_FLASH_REPO = "ACE-Music/ACE-Music-V1-Flash"
MODAL_ACE_MUSIC_FLASH_MS2_REPO = "mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder"
MODAL_ACE_MUSIC_FLASH_TOKENIZER_REPO = "HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer"
MODAL_ACE_MUSIC_FLASH_HISSYFILTER_REPO = "mcnameface/ACE-Music-v1-Flash-hissyfilter"
MODAL_ACE_MUSIC_FLASH_RELEASE_TAG = "v0.4.3"
MODAL_ACE_MUSIC_FLASH_LICENSE_NOTICE = (
    "Code under Apache-2.0; weights under ACE Music v1 Flash Community License Agreement "
    "(commercial use allowed under $500,000/yr gross revenue; client outputs permitted; "
    "hosted music-gen SaaS/API and AI distillation prohibited; --sheetsage2 and "
    "--audio-encoder extras are non-commercial/personal only)."
)
MODAL_SCRAGVAE_REPO = "scragnog/Ace-Step-1.5-ScragVAE"
MODAL_SCRAGVAE_LICENSE_NOTICE = (
    "scragnog/Ace-Step-1.5-ScragVAE (MIT license; drop-in retrained AutoencoderOobleck "
    "decoder restoring crisp >6 kHz transients and upper harmonic air for ACE-Step 1.5)."
)
MODAL_MRT3_REPO = "google/magenta-realtime"
MODAL_SHEETSAGE2_REPO = "m-a-p/SheetSage2"
MODAL_SHEETSAGE2_MERT_REPO = "m-a-p/MERT-v2-FullSong"
MODAL_SHEETSAGE2_LICENSE_NOTICE = (
    "m-a-p/SheetSage2 and m-a-p/MERT-v2-FullSong weights are CC-BY-NC-4.0 "
    "(non-commercial / private DJ prep only)."
)
MODAL_HUMANENESS_JUKEBOX_12_REPO = "laion/Humaneness-Jukebox-1.2"
MODAL_HUMANENESS_JUKEBOX_12_LICENSE_NOTICE = (
    "laion/Humaneness-Jukebox-1.2 (MixGRPO 4.17B DiT + On-Policy DPO 4.2B 5-Hz LM built on "
    "ACE-Step 1.5 XL; MITNC-1.1 license, 100% synthetic audio provenance)."
)
MODAL_LAION_497_AESTHETICS_REPO = "laion/clap2m-497-subgenre-aesthetics"
MODAL_CLAP2M_REPO = "laion/clap2-medium-audioxl-s1B"
MODAL_UNIVERSR_REPO = "woongzip1/universr-audio"
MODAL_DETTATO_REPO = "kobimusic/dettato"
MODAL_WARMUP_TARGETS: tuple[str, ...] = (
    "roformer",
    "subroformer",
    "subroformer_eco",
    "stem_fission",
    "ace_step_xl_turbo",
    "ace_step_xl_sft",
    "ace_step_xl_base",
    "ace_step_lm_4b",
    "scragvae",
    "ace_music_v1_flash",
    "ace_music_v1_flash_audio_encoder",
    "humaneness_jukebox_12",
    "mrt3",
    "sheetsage2",
    "clap2_l",
    "laion_497_aesthetics",
    "universr_48k",
    "dettato_midi",
    "all_core",
)
NONCOMMERCIAL_PRIVATE_PREP_STAMP = "NON_COMMERCIAL_PRIVATE_PREP_ONLY"
NONCOMMERCIAL_EXPERIMENTAL_TOOLS: dict[str, dict[str, str]] = {
    "deformer_12stem": {
        "repo_id": "facebook/DeFormer",
        "license": "CC-BY-NC-4.0",
        "task": "12-stem separation",
        "stamp": NONCOMMERCIAL_PRIVATE_PREP_STAMP,
    },
    "muscriptor_audio_to_midi": {
        "repo_id": "MuScriptor",
        "license": "CC-BY-NC-4.0",
        "task": "Audio-to-MIDI transcription",
        "stamp": NONCOMMERCIAL_PRIVATE_PREP_STAMP,
    },
    "muq_eval_critic": {
        "repo_id": "zhudi2825/MuQ-Eval-A1 (OpenMuQ/MuQ-large-msd-iter)",
        "license": "CC-BY-NC-4.0",
        "task": "Per-sample MOS quality critic (MuQ-310M backbone)",
        "stamp": NONCOMMERCIAL_PRIVATE_PREP_STAMP,
    },
}
MODAL_SUPPORTED_ENGINES: tuple[str, ...] = (
    "ace_music_v1_flash",
    "magenta_rt3_layer",
    "ace_step_15_xl",
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "humaneness_jukebox_12",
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
MODAL_EXTRA_PIP_PACKAGES: tuple[str, ...] = (
    "httpx>=0.27",
    "fastapi>=0.115",
    "google>=1.0",
    "google-genai>=1.0",
    "google-auth>=2.35",
    "google-auth-oauthlib>=1.2",
    "langgraph>=0.2",
    "langgraph-checkpoint-postgres>=2.0",
    "librosa>=0.10",
    "mutagen>=1.47",
    "pgvector>=0.3",
    "psycopg[binary,pool]>=3.2",
    "pyloudnorm>=0.1.1",
)
MODAL_NEURAL_PIP_PACKAGES: tuple[str, ...] = (
    "transformers>=4.46",
    "accelerate>=1.0",
    "safetensors>=0.4",
    "peft>=0.13",
)
MODAL_SURGERY_APT_PACKAGES: tuple[str, ...] = ("ffmpeg", "libsndfile1")
MODAL_SURGERY_PIP_PACKAGES: tuple[str, ...] = (
    "boto3>=1.35",
    "numpy>=1.26",
    "scipy>=1.14",
    "soundfile>=0.12",
    "pydantic>=2.9",
    "pyyaml>=6.0",
    "httpx>=0.27",
    "torch>=2.4",
    "torchaudio>=2.4",
    "onnxruntime-gpu>=1.19",
    "huggingface_hub>=0.26",
    "audio-separator[gpu]>=0.24",
    "diffusers>=0.31",
    "transformers>=4.46",
    "accelerate>=1.0",
    "safetensors>=0.4",
    "peft>=0.13",
)

modal: Any = None
try:
    import modal as _modal_sdk

    modal = _modal_sdk
except ImportError:  # pragma: no cover - optional in minimal CPU environments
    modal = None


class ModalPolicyViolationError(ValueError):
    """Raised when a Modal worker config violates $0/month free-tier guardrails."""


class StrictNeuralExecutionError(RuntimeError):
    """Raised when `strict_neural=True` and real neural weights or inference fail."""


class NonCommercialLicenseQuarantineError(PermissionError):
    """Raised when a CC-BY-NC 4.0 tool is invoked without explicit private DJ prep opt-in."""


def enforce_noncommercial_private_prep_guard(
    tool_id: str,
    *,
    allow_noncommercial_private_prep: bool = False,
) -> dict[str, str]:
    """Refuse execution of CC-BY-NC 4.0 tools unless explicitly enabled for private DJ prep."""
    cleaned = (tool_id or "").strip().lower()
    if cleaned not in NONCOMMERCIAL_EXPERIMENTAL_TOOLS:
        raise ValueError(
            f"Unknown experimental tool '{tool_id}'; expected one of "
            f"{tuple(sorted(NONCOMMERCIAL_EXPERIMENTAL_TOOLS))}"
        )
    spec = NONCOMMERCIAL_EXPERIMENTAL_TOOLS[cleaned]
    if allow_noncommercial_private_prep is not True:
        raise NonCommercialLicenseQuarantineError(
            f"Blocked non-commercial tool '{cleaned}' ({spec['repo_id']}, {spec['license']}): "
            "commercial use is forbidden. Pass allow_noncommercial_private_prep=True ONLY for "
            "private DJ prep."
        )
    return dict(spec)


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
    """Resolve `B2Config` (Backblaze B2 or Cloudflare R2) from call-time dict or container env."""
    if not b2_config:
        return B2Config.from_env()

    provider = (b2_config.get("provider") or "").strip().lower()
    endpoint = (
        b2_config.get("endpoint_url")
        or b2_config.get("R2_ENDPOINT_URL")
        or b2_config.get("B2_ENDPOINT_URL")
        or ""
    ).strip()
    bucket = (
        b2_config.get("bucket_name")
        or b2_config.get("R2_BUCKET_NAME")
        or b2_config.get("B2_BUCKET_NAME")
        or ""
    ).strip()
    if provider == "modal_volume" or endpoint.lower().startswith("modal://"):
        vol_name = (
            bucket
            or (
                endpoint[len("modal://") :].strip("/")
                if endpoint.lower().startswith("modal://")
                else ""
            )
            or DEFAULT_MODAL_STAGING_VOLUME
        )
        return B2Config.modal_volume(vol_name)
    key_id = (
        b2_config.get("access_key_id")
        or b2_config.get("R2_ACCESS_KEY_ID")
        or b2_config.get("B2_KEY_ID")
        or b2_config.get("B2_ACCESS_KEY_ID")
        or ""
    ).strip()
    app_key = (
        b2_config.get("secret_access_key")
        or b2_config.get("R2_SECRET_ACCESS_KEY")
        or b2_config.get("B2_APP_KEY")
        or b2_config.get("B2_APPLICATION_KEY")
        or ""
    ).strip()
    region = (
        b2_config.get("region_name")
        or b2_config.get("R2_REGION")
        or b2_config.get("B2_REGION")
        or ""
    ).strip()

    normalized_env: dict[str, str] = {}
    is_r2 = provider == "cloudflare_r2" or "r2.cloudflarestorage.com" in endpoint.lower()
    if is_r2:
        if endpoint:
            normalized_env["R2_ENDPOINT_URL"] = endpoint
        if bucket:
            normalized_env["R2_BUCKET_NAME"] = bucket
        if key_id:
            normalized_env["R2_ACCESS_KEY_ID"] = key_id
        if app_key:
            normalized_env["R2_SECRET_ACCESS_KEY"] = app_key
        if region:
            normalized_env["R2_REGION"] = region
    else:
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
    if resolved_engine == "humaneness_jukebox_12":
        return cache_dir / "humaneness-jukebox-1.2"
    if resolved_engine == "ace_step_15_xl_sft":
        return cache_dir / "acestep-v15-xl-sft"
    if resolved_engine == "ace_step_15_xl_base":
        return cache_dir / "acestep-v15-xl-base"
    if resolved_engine == "magenta_rt3_layer":
        return cache_dir / "mrt3"
    turbo_dir = cache_dir / "acestep-v15-xl-turbo"
    legacy_dir = cache_dir / "ace-step-1.5-xl"
    if turbo_dir.is_dir() and any(turbo_dir.iterdir()):
        return turbo_dir
    if legacy_dir.is_dir() and any(legacy_dir.iterdir()):
        return legacy_dir
    return turbo_dir


def _normalize_remix_strength(
    remix_strength: float | int | str | None, default: float = 0.65
) -> float:
    """Clamp `remix_strength` cleanly to [0.15, 0.95]."""
    if remix_strength is None:
        return default
    if isinstance(remix_strength, str):
        cleaned = remix_strength.strip()
        if not cleaned:
            return default
        val = float(cleaned)
    else:
        val = float(remix_strength)
    if not np.isfinite(val):
        return default
    return round(max(0.15, min(0.95, val)), 3)


def _normalize_lora_scale(lora_scale: float | int | str | None, default: float = 0.75) -> float:
    """Clamp `lora_scale` cleanly to [0.0, 1.0]."""
    if lora_scale is None:
        return default
    if isinstance(lora_scale, str):
        cleaned = lora_scale.strip()
        if not cleaned:
            return default
        val = float(cleaned)
    else:
        val = float(lora_scale)
    if not np.isfinite(val):
        return default
    return round(max(0.0, min(1.0, val)), 3)


def _resolve_lora_adapter_path(lora_adapter_name: str, cache_dir: Path) -> Path | None:
    """Resolve optional LoRA `.safetensors` file or adapter dir under `/models_cache/loras/`."""
    cleaned = Path(lora_adapter_name.strip()).name if lora_adapter_name.strip() else ""
    if not cleaned:
        return None
    loras_root = cache_dir / "loras"
    candidates = [
        loras_root / cleaned,
        loras_root / f"{cleaned}.safetensors",
    ]
    for candidate in candidates:
        if candidate.is_file() or (candidate.is_dir() and any(candidate.iterdir())):
            return candidate
    return None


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


def _normalize_retake_window(
    retake_at_sec: float | int | str | None,
    retake_end_sec: float | int | str | None,
    *,
    duration_sec: float | None = None,
) -> tuple[float | None, float | None]:
    """Validate optional surgical repair window `(start_sec, end_sec)` with `end > start + 1.0`."""
    start = _normalize_retake_at_sec(retake_at_sec)
    if start is None:
        return None, None
    start_r = round(start, 2)
    end = _normalize_retake_at_sec(retake_end_sec)
    if end is None:
        return start_r, None
    if duration_sec is not None and np.isfinite(duration_sec) and duration_sec > 0.0:
        end = min(end, float(duration_sec))
    if end <= start_r + 1.0:
        return start_r, None
    return start_r, round(end, 2)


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


def _write_pipeline_audio_to_wav(
    raw_output: Any,
    output_wav_path: Path,
    default_sr: int = 48000,
) -> bool:
    """Persist `transformers` text-to-audio pipeline output dict/array to 48 kHz 24-bit WAV."""
    audio_data: Any = None
    sr = default_sr
    if isinstance(raw_output, Mapping):
        audio_data = raw_output.get("audio")
        if raw_output.get("sampling_rate") is not None:
            sr = int(raw_output["sampling_rate"])
    elif isinstance(raw_output, list) and raw_output and isinstance(raw_output[0], Mapping):
        audio_data = raw_output[0].get("audio")
        if raw_output[0].get("sampling_rate") is not None:
            sr = int(raw_output[0]["sampling_rate"])
    elif raw_output is not None:
        audio_data = raw_output

    if audio_data is None:
        return False

    arr = np.asarray(audio_data, dtype=np.float64)
    arr = np.squeeze(arr)
    if arr.size == 0:
        return False
    if arr.ndim == 1:
        stereo = np.column_stack([arr, arr])
    elif arr.ndim == 2:
        if arr.shape[0] <= 2 and arr.shape[1] > 2:
            arr = arr.T
        stereo = arr[:, :2] if arr.shape[1] >= 2 else np.repeat(arr, 2, axis=1)
    else:
        return False

    peak = float(np.max(np.abs(stereo)))
    if peak > 1.0 and peak > 1e-12:
        stereo = stereo / peak * (10.0 ** (-1.0 / 20.0))
    sf.write(str(output_wav_path), stereo, sr, subtype="PCM_24", format="WAV")
    return output_wav_path.is_file() and output_wav_path.stat().st_size > 0


def _extract_acemusic_song_id(stdout_text: str) -> str | None:
    """Parse song ID from `acemusic upload --json` stdout payload."""
    cleaned = (stdout_text or "").strip()
    if not cleaned:
        return None
    for candidate in (cleaned, *reversed(cleaned.splitlines())):
        line = candidate.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, Mapping):
            for key in ("id", "song_id"):
                val = payload.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            nested = payload.get("song")
            if isinstance(nested, Mapping):
                for key in ("id", "song_id"):
                    val = nested.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
    return None


def _run_acemusic_flash_cli(
    *,
    acemusic_bin: str,
    model_dir: Path,
    source_wav_path: Path,
    output_wav_path: Path,
    prompt: str,
    duration_sec: float,
    checkpoint_id: str,
    conditioning: Mapping[str, Any],
    retake_at_sec: float | None = None,
    retake_end_sec: float | None = None,
    lora_path: Path | None = None,
    lora_scale: float = 0.75,
    reference_wav_path: Path | None = None,
    ranking_out: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
    volume: Any = None,
    neural_batch_scorer: Callable[..., list[dict[str, Any]]] | None = None,
    run_cmd: Callable[..., Any] | None = None,
) -> tuple[bool, str | None, str, str]:
    """Run upstream `acemusic` CLI (`service start` -> `run` or `upload/edit/encode/retake`).

    Passes concise producer captions (`<= 520` chars), `--lyrics-file`, explicit `--plan`
    (locking BPM, musical key, timesignature, duration, language), `--loop-depth` (`3` for
    studio/master, `2` for fast), `--seed`, `--whole-song`, and Best-of-N (`<= 4`) multi-seed
    selection inside the SAME resident service. Always stops the headless local service and
    removes the isolated temp library directory in `finally`.
    Never invokes non-commercial `--sheetsage2` or `--audio-encoder` setup flags.
    """
    from packages.mcp_dsp_analyzer import audit_audio_integrity

    runner = run_cmd if run_cmd is not None else subprocess.run
    start_timeout_sec = 120
    run_timeout_sec = 180
    cli_t0 = time.monotonic()
    lib_dir = output_wav_path.parent / "acemusic_lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    service_log_path = lib_dir / "service.log"
    cli_env = {
        **os.environ,
        "ACEMUSIC_PYTHON": sys.executable,
        "ACEMUSIC_AUTO_CONFIG": "0",
        "ACEMUSIC_COMPILE": "0",
        "ACEMUSIC_SERVICE_LOG": str(service_log_path),
        "XDG_DATA_HOME": str(lib_dir / "xdg_data"),
        "XDG_CONFIG_HOME": str(lib_dir / "xdg_config"),
    }

    cond = dict(conditioning or {})
    clean_prompt = _condense_acestep_dit_caption(prompt, max_chars=520)
    raw_max_wall = cond.get("flash_max_wall_sec")
    try:
        max_total_wall_sec = max(0.0, float(raw_max_wall)) if raw_max_wall is not None else 320.0
    except (TypeError, ValueError):
        max_total_wall_sec = 320.0

    # Resolve Wave 8 Flash loop depth (`3` = 40 layers/token on studio/master, `2` on fast)
    raw_loop_depth = cond.get("flash_loop_depth")
    requested_loop_depth: int | None = None
    if raw_loop_depth is not None:
        with contextlib.suppress(TypeError, ValueError):
            parsed_depth = int(raw_loop_depth)
            if parsed_depth in (2, 3):
                requested_loop_depth = parsed_depth
    else:
        q_mode_flash = str(cond.get("quality_mode") or "").strip().lower()
        if q_mode_flash in ("studio", "master"):
            requested_loop_depth = 3
        elif q_mode_flash == "fast":
            requested_loop_depth = 2

    def _read_service_log_tail(max_chars: int = 400) -> str:
        for candidate_log in (
            service_log_path,
            lib_dir / "xdg_data" / "acemusic" / "service.log",
        ):
            try:
                if candidate_log.is_file() and candidate_log.stat().st_size > 0:
                    raw_text = candidate_log.read_text(encoding="utf-8", errors="replace")
                    flat = " ".join(raw_text.split())
                    if flat:
                        return flat[-max_chars:]
            except OSError:
                continue
        return ""

    def _extract_failure_detail(proc: Any, *, max_chars: int = 220) -> str:
        stderr_txt = " ".join(str(getattr(proc, "stderr", "") or "").split())
        stdout_txt = " ".join(str(getattr(proc, "stdout", "") or "").split())
        detail = stderr_txt or stdout_txt or _read_service_log_tail(max_chars)
        return detail[:max_chars] if detail else ""

    def _invoke(cmd: list[str], *, cmd_timeout: int = run_timeout_sec) -> Any:
        try:
            return runner(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=cmd_timeout,
                env=cli_env,
            )
        except subprocess.TimeoutExpired as exc:
            out_raw = exc.stdout if isinstance(exc.stdout, str) else ""
            err_raw = exc.stderr if isinstance(exc.stderr, str) else ""
            tail = _read_service_log_tail(300) or " ".join(err_raw.split())[-300:]
            msg = f"timeout after {cmd_timeout}s" + (f"; {tail}" if tail else "")
            return subprocess.CompletedProcess(cmd, 124, stdout=out_raw, stderr=msg)

    def _log_cli_err(stage: str, proc: Any) -> str:
        detail = _extract_failure_detail(proc, max_chars=300)
        if detail:
            _log_progress(
                "synthesis",
                f"acemusic {stage} exit={getattr(proc, 'returncode', 1)} detail={detail}",
            )
        return detail[:220]

    def _is_decodable_real_wav(path: Path) -> bool:
        return path.is_file() and path.stat().st_size >= 256

    def _build_start_cmd(
        *,
        lm_backend: str,
        target_dir: Path | None = None,
        bits: int | None = None,
        precision: str | None = None,
        staged: bool = False,
        loop_depth: int | None = None,
    ) -> list[str]:
        cmd: list[str] = [
            acemusic_bin,
            "service",
            "start",
            "--models",
            str(model_dir),
            "--out",
            str(lib_dir),
            "--backend",
            "pytorch",
            "--lm-backend",
            lm_backend,
            "--model",
            "flash",
        ]
        if precision:
            cmd.extend(["--precision", precision])
        if target_dir is not None:
            cmd.extend(["--target", str(target_dir)])
        elif bits is not None:
            cmd.extend(["--bits", str(int(bits))])
        if staged:
            cmd.append("--staged")
        if loop_depth is not None:
            cmd.extend(["--loop-depth", str(int(loop_depth))])
        if lora_path is not None:
            cmd.extend(["--lora", str(lora_path), "--lora-scale", f"{float(lora_scale):g}"])
        cmd.append("--json")
        return cmd

    def _start_service(cmd: list[str], label: str) -> tuple[bool, int, float, str]:
        t_start = time.monotonic()
        proc = _invoke(cmd, cmd_timeout=start_timeout_sec)
        elapsed = time.monotonic() - t_start
        rc = int(getattr(proc, "returncode", 1))
        if rc == 0:
            _log_progress(
                "synthesis",
                f"acemusic service start ({label}) ready in {elapsed:.1f}s",
            )
            return True, 0, elapsed, ""
        detail = _log_cli_err(f"service start ({label})", proc)
        return False, rc, elapsed, detail

    # Wave 44 Breakthrough: On a 24 GB Modal L4, Flash 2B LM + 2B DiT needs only ~10 GB in BF16!
    # Running full BF16 eliminates INT8 quantization jitter on hi-hat micro-timing & enables
    # `--style` audio-encoder conditioning cleanly.
    lm_bf16_dir = model_dir / "lm"
    lm_int8_dir = model_dir / "lm-int8"
    if (lm_bf16_dir / "config.json").is_file():
        primary_kwargs: dict[str, Any] = {
            "lm_backend": "nanovllm",
            "target_dir": lm_bf16_dir,
            "precision": "bf16",
        }
        primary_label = "nanovllm:lm-bf16"
    elif (lm_int8_dir / "config.json").is_file():
        primary_kwargs = {"lm_backend": "nanovllm", "target_dir": lm_int8_dir}
        primary_label = "nanovllm:lm-int8"
    else:
        primary_kwargs = {"lm_backend": "nanovllm", "bits": 8}
        primary_label = "nanovllm:bits8"
    primary_start_cmd = _build_start_cmd(**primary_kwargs, loop_depth=requested_loop_depth)
    fallback_start_cmd = _build_start_cmd(
        lm_backend="transformers", staged=True, loop_depth=requested_loop_depth
    )

    service_started = False
    active_lm_backend = primary_label
    active_loop_depth: int | None = requested_loop_depth
    service_start_elapsed_sec = 0.0
    _log_progress(
        "model_cache",
        f"Invoking acemusic CLI with cached weights '{model_dir}' "
        f"(loop_depth={requested_loop_depth or 'default'}).",
    )
    try:
        started_ok, start_rc, service_start_elapsed_sec, start_detail = _start_service(
            primary_start_cmd,
            f"{primary_label}:r{requested_loop_depth}" if requested_loop_depth else primary_label,
        )
        if not started_ok and requested_loop_depth is not None:
            low_err = start_detail.lower()
            if any(tok in low_err for tok in ("loop-depth", "unrecognized", "unknown option")):
                _log_progress(
                    "synthesis",
                    f"acemusic CLI rejected --loop-depth {requested_loop_depth}; "
                    "retrying primary start with default loop depth.",
                )
                active_loop_depth = None
                primary_no_loop = _build_start_cmd(**primary_kwargs, loop_depth=None)
                fallback_start_cmd = _build_start_cmd(
                    lm_backend="transformers", staged=True, loop_depth=None
                )
                started_ok, start_rc, service_start_elapsed_sec, start_detail = _start_service(
                    primary_no_loop, primary_label
                )
        if not started_ok:
            _log_progress(
                "synthesis",
                f"acemusic {primary_label} start failed (exit={start_rc}); "
                "falling back to transformers --staged.",
            )
            with contextlib.suppress(Exception):
                _invoke([acemusic_bin, "service", "stop", "--json"], cmd_timeout=30)
            active_lm_backend = "transformers:staged"
            started_ok, start_rc, service_start_elapsed_sec, fb_detail = _start_service(
                fallback_start_cmd, "transformers:staged"
            )
            if not started_ok:
                detail = fb_detail or start_detail or _read_service_log_tail(220)
                reason = f"acemusic_service_start_exit_{start_rc}" + (
                    f":{detail}" if detail else ""
                )
                return (
                    False,
                    reason,
                    "dsp_ace_music_v1_flash_fallback",
                    checkpoint_id,
                )
        service_started = True

        if retake_at_sec is not None:
            resolved_retake_start, resolved_retake_end = _normalize_retake_window(
                retake_at_sec,
                retake_end_sec if retake_end_sec is not None else cond.get("retake_end_sec"),
            )
            upload_proc = _invoke([acemusic_bin, "upload", str(source_wav_path), "--json"])
            if int(getattr(upload_proc, "returncode", 1)) != 0:
                detail = _log_cli_err("upload", upload_proc)
                return (
                    False,
                    f"acemusic_upload_exit_{getattr(upload_proc, 'returncode', 1)}"
                    + (f":{detail}" if detail else ""),
                    "dsp_ace_music_v1_flash_fallback",
                    checkpoint_id,
                )
            song_id = _extract_acemusic_song_id(str(getattr(upload_proc, "stdout", "")))
            if not song_id:
                return (
                    False,
                    "acemusic_upload_missing_song_id",
                    "dsp_ace_music_v1_flash_fallback",
                    checkpoint_id,
                )

            # Best-effort description attachment before encoding/retaking
            _invoke([acemusic_bin, "edit", song_id, "--description", clean_prompt, "--json"])

            encode_proc = _invoke([acemusic_bin, "encode", song_id, "--json"])
            if int(getattr(encode_proc, "returncode", 1)) != 0:
                detail = _log_cli_err("encode", encode_proc)
                return (
                    False,
                    f"acemusic_encode_exit_{getattr(encode_proc, 'returncode', 1)}"
                    + (f":{detail}" if detail else ""),
                    "dsp_ace_music_v1_flash_fallback",
                    checkpoint_id,
                )

            raw_replace_lyrics = str(cond.get("lyrics") or "").strip()
            replace_lyrics_path: Path | None = None
            if raw_replace_lyrics and raw_replace_lyrics.lower() != "[instrumental]":
                replace_lyrics_path = lib_dir / "replace_lyrics.txt"
                replace_lyrics_path.write_text(raw_replace_lyrics + "\n", encoding="utf-8")

            use_replace_cmd = (
                resolved_retake_start is not None
                and resolved_retake_end is not None
                and resolved_retake_end > resolved_retake_start + 1.0
                and resolved_retake_start >= 1.0
            )
            if (
                use_replace_cmd
                and resolved_retake_start is not None
                and resolved_retake_end is not None
            ):
                replace_cmd: list[str] = [
                    acemusic_bin,
                    "replace",
                    song_id,
                    "--from",
                    f"{resolved_retake_start:g}",
                    "--to",
                    f"{resolved_retake_end:g}",
                    "--description",
                    clean_prompt,
                ]
                if replace_lyrics_path is not None:
                    replace_cmd.extend(["--lyrics-file", str(replace_lyrics_path)])
                replace_cmd.extend(["--format", "wav", "-o", str(output_wav_path), "--json"])
                t_replace = time.monotonic()
                rep_proc = _invoke(replace_cmd)
                rep_elapsed = time.monotonic() - t_replace
                if (
                    int(getattr(rep_proc, "returncode", 1)) == 0
                    and output_wav_path.is_file()
                    and output_wav_path.stat().st_size > 0
                ):
                    _log_progress(
                        "synthesis",
                        f"acemusic replace [{resolved_retake_start:g}s..{resolved_retake_end:g}s] "
                        f"completed in {rep_elapsed:.1f}s.",
                    )
                    return True, None, "ace_music_v1_flash_replace_gpu", checkpoint_id
                rep_detail = _log_cli_err("replace", rep_proc)
                low_rep = rep_detail.lower()
                if any(
                    tok in low_rep
                    for tok in (
                        "unknown",
                        "unrecognized",
                        "unexpected argument",
                        "no such subcommand",
                        "invalid subcommand",
                    )
                ):
                    _log_progress(
                        "synthesis",
                        "acemusic CLI rejected 'replace'; falling back cleanly to 'retake'.",
                    )
                else:
                    return (
                        False,
                        f"acemusic_replace_exit_{getattr(rep_proc, 'returncode', 1)}"
                        + (f":{rep_detail}" if rep_detail else ""),
                        "dsp_ace_music_v1_flash_fallback",
                        checkpoint_id,
                    )

            t_retake = time.monotonic()
            proc = _invoke(
                [
                    acemusic_bin,
                    "retake",
                    song_id,
                    "--at",
                    f"{retake_at_sec:g}",
                    "--format",
                    "wav",
                    "-o",
                    str(output_wav_path),
                    "--json",
                ]
            )
            retake_elapsed = time.monotonic() - t_retake
            if (
                int(getattr(proc, "returncode", 1)) == 0
                and output_wav_path.is_file()
                and output_wav_path.stat().st_size > 0
            ):
                _log_progress(
                    "synthesis",
                    f"acemusic retake completed in {retake_elapsed:.1f}s.",
                )
                return True, None, "ace_music_v1_flash_gpu", checkpoint_id
            detail = _log_cli_err("retake", proc)
            return (
                False,
                f"acemusic_cli_exit_{getattr(proc, 'returncode', 1)}"
                + (f":{detail}" if detail else ""),
                "dsp_ace_music_v1_flash_fallback",
                checkpoint_id,
            )

        effective_duration = float(duration_sec)
        rec_dur = cond.get("recommended_max_duration")
        if rec_dur is not None:
            with contextlib.suppress(TypeError, ValueError):
                parsed_rec = float(rec_dur)
                if parsed_rec > 0.0:
                    effective_duration = min(parsed_rec, 600.0)

        abc_score = str(cond.get("abc_score") or "").strip()
        if not abc_score and bool(cond.get("abc_plan_first")):
            plan_proc = _invoke([acemusic_bin, "run", clean_prompt, "--abc", "--json"])
            plan_stdout = str(getattr(plan_proc, "stdout", "") or "")
            remixer_path: Path | None = None
            for base in Path(__file__).resolve().parents:
                for rel in (
                    Path("orchestrator") / "abc_remixer.py",
                    Path("packages") / "orchestrator" / "abc_remixer.py",
                ):
                    candidate_path = base / rel
                    if candidate_path.is_file():
                        remixer_path = candidate_path
                        break
                if remixer_path is not None:
                    break
            if remixer_path is not None and remixer_path.is_file():
                spec = importlib.util.spec_from_file_location("_modal_abc_remixer", remixer_path)
                if spec is not None and spec.loader is not None:
                    remixer_mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(remixer_mod)
                    planned_abc = remixer_mod.extract_abc_from_text(plan_stdout)
                    if planned_abc:
                        opts = cond.get("abc_remix_options")
                        opts_map = opts if isinstance(opts, Mapping) else {}
                        remixed = remixer_mod.remix_abc_score(
                            planned_abc,
                            contour_strategy=opts_map.get("contour_strategy", "core_preserving"),
                            core_similarity=float(opts_map.get("core_similarity", 0.30)),
                            variation_strength=float(opts_map.get("variation_strength", 0.65)),
                            rhythm_jitter=float(opts_map.get("rhythm_jitter", 0.0)),
                            reharmonize_mode=opts_map.get("reharmonize_mode", "keep_chords"),
                            ins_track_mode=opts_map.get("ins_track_mode", "clear_to_rests"),
                            seed=int(opts_map.get("seed", 42)),
                        )
                        abc_score = remixed.remixed_abc
                        effective_duration = min(float(remixed.recommended_max_duration), 600.0)

        # Prepare optional structured lyrics file (`--lyrics-file`)
        raw_lyrics = str(cond.get("lyrics") or "").strip()
        lyrics_path: Path | None = None
        if raw_lyrics and raw_lyrics.lower() != "[instrumental]":
            lyrics_path = lib_dir / "lyrics.txt"
            lyrics_path.write_text(raw_lyrics + "\n", encoding="utf-8")

        # Prepare optional explicit plan file (`--plan`) when not following an ABC score
        plan_path: Path | None = None
        if not abc_score:
            raw_plan_yaml = str(cond.get("flash_plan_yaml") or "").strip()
            if raw_plan_yaml:
                plan_path = lib_dir / "plan.yaml"
                plan_path.write_text(raw_plan_yaml.rstrip() + "\n", encoding="utf-8")
            elif cond.get("bpm") is not None or str(cond.get("key_musical") or "").strip():
                plan_lines: list[str] = []
                raw_bpm_val = cond.get("bpm")
                if raw_bpm_val is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        b_int = round(float(raw_bpm_val))
                        if 60 <= b_int <= 200:
                            plan_lines.append(f"bpm: {b_int}")
                plan_lines.append(f"caption: {clean_prompt}")
                plan_lines.append(
                    f"duration: {int(max(15, min(600, round(float(effective_duration)))))}"
                )
                k_str = str(cond.get("key_musical") or "").strip()
                if k_str:
                    plan_lines.append(f"keyscale: {k_str}")
                if not bool(cond.get("instrumental", False)):
                    lang_str = str(cond.get("language") or "en").strip() or "en"
                    if lang_str.lower() != "instrumental":
                        plan_lines.append(f"language: {lang_str}")
                ts_str = str(cond.get("timesignature") or "4").strip() or "4"
                plan_lines.append(f"timesignature: {ts_str}")
                plan_path = lib_dir / "plan.yaml"
                plan_path.write_text("\n".join(plan_lines) + "\n", encoding="utf-8")

        abc_path: Path | None = None
        if abc_score:
            cleaned_abc = re.sub(r"</?abc\s*>", "", abc_score, flags=re.IGNORECASE).strip()
            abc_path = lib_dir / "score.abc"
            abc_path.write_text(cleaned_abc + "\n", encoding="utf-8")

        # License-safe private-prep extras: ONLY enabled when explicitly permitted AND weights exist
        allow_nc = bool(cond.get("allow_noncommercial_private_prep", False))
        audio_enc_dir = model_dir / "audio-encoder"
        has_audio_enc = audio_enc_dir.is_dir() and any(audio_enc_dir.iterdir())
        has_hissy = has_audio_enc and any(audio_enc_dir.rglob("*hissy*"))

        def _build_run_args(target_wav: Path, seed_val: int) -> list[str]:
            cmd: list[str] = [
                acemusic_bin,
                "run",
                clean_prompt,
                "--duration",
                f"{effective_duration:g}",
                "--seed",
                str(int(seed_val)),
                "--whole-song",
                "--format",
                "wav",
                "-o",
                str(target_wav),
                "--json",
            ]
            if lyrics_path is not None:
                cmd.extend(["--lyrics-file", str(lyrics_path)])
            if plan_path is not None:
                cmd.extend(["--plan", str(plan_path), "--plan-caption-prompt"])
            if abc_path is not None:
                cmd.extend(["--score", str(abc_path)])
            if allow_nc and has_audio_enc:
                if (
                    reference_wav_path is not None
                    and reference_wav_path.is_file()
                    and not abc_score
                ):
                    # Wave 44: `--style-as both` locks real-record drum/bass/mix fidelity harder on
                    # instrumental and minimal-hook club tracks; `slot` preserves dense lyrics.
                    vm_low = str(cond.get("vocal_mode") or "").strip().lower()
                    style_as_mode = (
                        "both"
                        if (
                            bool(cond.get("is_instrumental"))
                            or vm_low
                            in (
                                "instrumental_dub",
                                "build_hook_only",
                                "micro_chops",
                                "deadpan_mantra",
                            )
                        )
                        else "slot"
                    )
                    cmd.extend(["--style", str(reference_wav_path), "--style-as", style_as_mode])
                if has_hissy:
                    cmd.extend(["--hissyfilter", "0.65"])
            return cmd

        try:
            num_candidates = max(1, min(6, int(cond.get("num_candidates") or 1)))
        except (TypeError, ValueError):
            num_candidates = 1

        raw_seed = cond.get("seed")
        if raw_seed is not None:
            try:
                base_seed = int(raw_seed)
            except (TypeError, ValueError):
                base_seed = int.from_bytes(os.urandom(4), "big") % 1_000_000
        else:
            base_seed = int.from_bytes(os.urandom(4), "big") % 1_000_000

        if num_candidates == 1:
            t_run = time.monotonic()
            proc = _invoke(_build_run_args(output_wav_path, base_seed))
            run_elapsed = time.monotonic() - t_run
            if (
                int(getattr(proc, "returncode", 1)) != 0
                or not output_wav_path.is_file()
                or output_wav_path.stat().st_size == 0
            ):
                detail = _log_cli_err("run", proc)
                return (
                    False,
                    f"acemusic_cli_exit_{getattr(proc, 'returncode', 1)}"
                    + (f":{detail}" if detail else ""),
                    "dsp_ace_music_v1_flash_fallback",
                    checkpoint_id,
                )
            _log_progress(
                "synthesis",
                f"acemusic run seed={base_seed} completed in {run_elapsed:.1f}s.",
            )
            if _is_decodable_real_wav(output_wav_path):
                integrity = audit_audio_integrity(output_wav_path)
                if not integrity.passed:
                    _log_progress(
                        "synthesis",
                        "ACE-Music Flash integrity gate failed on seed "
                        f"{base_seed} ({', '.join(integrity.failure_reasons)}); retrying new seed.",
                    )
                    retry_seed = (base_seed + 7919) % 1_000_000
                    t_retry = time.monotonic()
                    retry_proc = _invoke(_build_run_args(output_wav_path, retry_seed))
                    retry_elapsed = time.monotonic() - t_retry
                    if (
                        int(getattr(retry_proc, "returncode", 1)) != 0
                        or not output_wav_path.is_file()
                        or not audit_audio_integrity(output_wav_path).passed
                    ):
                        _log_cli_err("run retry", retry_proc)
                        return (
                            False,
                            "acemusic_integrity_failed:" + ",".join(integrity.failure_reasons),
                            "dsp_ace_music_v1_flash_fallback",
                            checkpoint_id,
                        )
                    _log_progress(
                        "synthesis",
                        f"acemusic run retry seed={retry_seed} completed in {retry_elapsed:.1f}s.",
                    )
            if ranking_out is not None:
                ranking_out.clear()
                ranking_out.update(
                    {
                        "num_candidates": 1,
                        "selected_index": 0,
                        "flash_lm_backend": active_lm_backend,
                        "flash_loop_depth": active_loop_depth,
                        "flash_service_start_sec": round(service_start_elapsed_sec, 2),
                    }
                )
            return True, None, "ace_music_v1_flash_gpu", checkpoint_id

        # Best-of-N multi-seed generation inside the SAME resident `acemusic` service!
        cand_wavs: list[Path] = []
        valid_wavs: list[Path] = []
        last_rc = 1
        last_detail = ""
        last_cand_elapsed = 0.0
        for idx in range(num_candidates):
            elapsed_wall = time.monotonic() - cli_t0
            est_next = max(30.0, last_cand_elapsed * 1.15)
            if (
                idx > 0
                and valid_wavs
                and (
                    elapsed_wall >= max_total_wall_sec
                    or (max_total_wall_sec > 0.0 and elapsed_wall + est_next > max_total_wall_sec)
                )
            ):
                _log_progress(
                    "synthesis",
                    "ACE-Music Flash Best-of-N wall-clock budget reached after "
                    f"{len(valid_wavs)} valid candidate(s) "
                    f"(elapsed={elapsed_wall:.1f}s, est_next={est_next:.1f}s, "
                    f"cap={max_total_wall_sec:.0f}s); returning best valid take.",
                )
                break
            seed_i = (base_seed + idx * 7919) % 1_000_000
            cand_path = lib_dir / f"flash_cand_{idx}.wav"
            cand_timeout = (
                max(45, min(run_timeout_sec, int(max_total_wall_sec - (time.monotonic() - cli_t0))))
                if max_total_wall_sec > 0.0
                else run_timeout_sec
            )
            t_cand = time.monotonic()
            proc_i = _invoke(_build_run_args(cand_path, seed_i), cmd_timeout=cand_timeout)
            cand_elapsed = time.monotonic() - t_cand
            last_cand_elapsed = cand_elapsed
            last_rc = int(getattr(proc_i, "returncode", 1))
            if last_rc == 0 and cand_path.is_file() and cand_path.stat().st_size > 0:
                _log_progress(
                    "synthesis",
                    f"acemusic run cand {idx + 1}/{num_candidates} seed={seed_i} "
                    f"completed in {cand_elapsed:.1f}s.",
                )
                cand_wavs.append(cand_path)
                if _is_decodable_real_wav(cand_path):
                    if audit_audio_integrity(cand_path).passed:
                        valid_wavs.append(cand_path)
                else:
                    valid_wavs.append(cand_path)
            else:
                last_detail = _log_cli_err(f"run cand {idx + 1}", proc_i)

        if not valid_wavs:
            # One final rescue attempt with a fresh seed if every candidate tripped integrity
            rescue_seed = (base_seed + 104729) % 1_000_000
            rescue_path = lib_dir / "flash_cand_rescue.wav"
            t_rescue = time.monotonic()
            rescue_proc = _invoke(_build_run_args(rescue_path, rescue_seed))
            rescue_elapsed = time.monotonic() - t_rescue
            if (
                int(getattr(rescue_proc, "returncode", 1)) == 0
                and rescue_path.is_file()
                and rescue_path.stat().st_size > 0
                and (
                    not _is_decodable_real_wav(rescue_path)
                    or audit_audio_integrity(rescue_path).passed
                )
            ):
                _log_progress(
                    "synthesis",
                    f"acemusic rescue seed={rescue_seed} completed in {rescue_elapsed:.1f}s.",
                )
                valid_wavs.append(rescue_path)
            else:
                rescue_detail = _log_cli_err("run rescue", rescue_proc)
                detail = rescue_detail or last_detail
                reason = (
                    "acemusic_integrity_failed_all_candidates"
                    if cand_wavs
                    else f"acemusic_cli_exit_{last_rc}" + (f":{detail}" if detail else "")
                )
                return False, reason, "dsp_ace_music_v1_flash_fallback", checkpoint_id

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        if len(valid_wavs) > 1 and all(_is_decodable_real_wav(p) for p in valid_wavs):
            if service_started:
                with contextlib.suppress(Exception):
                    _invoke([acemusic_bin, "service", "stop", "--json"], cmd_timeout=20)
                service_started = False
            target_genre = str(cond.get("target_genre") or "uk_garage")
            target_bpm_val: float | None = None
            if cond.get("bpm") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    target_bpm_val = float(cond["bpm"])
            taste_prof = (
                cond.get("taste_profile")
                if isinstance(cond.get("taste_profile"), Mapping)
                else None
            )
            crate_dna_cfg = (
                cond.get("crate_dna") if isinstance(cond.get("crate_dna"), Mapping) else None
            )
            neural_scores = _score_candidates_via_modal_clap2_batch(
                valid_wavs,
                text_prompt=clean_prompt,
                conditioning=cond,
                cache_dir=cache_dir,
                volume=volume,
                neural_batch_scorer=neural_batch_scorer,
            )
            best_idx, best_path, rank_report = rank_synthesis_candidates(
                valid_wavs,
                source_wav_path=(
                    source_wav_path
                    if source_wav_path.is_file() and source_wav_path.stat().st_size > 0
                    else None
                ),
                target_genre=target_genre,
                target_bpm=target_bpm_val,
                remix_strength=float(cond.get("remix_strength") or 0.65),
                taste_profile=taste_prof,
                crate_dna=crate_dna_cfg,
                text_prompt=clean_prompt,
                cache_dir=cache_dir,
                neural_candidate_scores=neural_scores,
            )
            shutil.copy2(best_path, output_wav_path)
            if ranking_out is not None:
                ranking_out.clear()
                ranking_out.update(rank_report)
                ranking_out["flash_lm_backend"] = active_lm_backend
                ranking_out["flash_loop_depth"] = active_loop_depth
                ranking_out["flash_service_start_sec"] = round(service_start_elapsed_sec, 2)
            _log_progress(
                "synthesis",
                f"ACE-Music Flash Best-of-{len(valid_wavs)} ({rank_report.get('ranking_mode')}) "
                f"selected candidate #{best_idx + 1} "
                f"(score={rank_report['selected_score']:.2f}/10).",
            )
        else:
            shutil.copy2(valid_wavs[0], output_wav_path)
            if ranking_out is not None:
                ranking_out.clear()
                ranking_out.update(
                    {
                        "num_candidates": len(valid_wavs),
                        "selected_index": 0,
                        "flash_lm_backend": active_lm_backend,
                        "flash_loop_depth": active_loop_depth,
                        "flash_service_start_sec": round(service_start_elapsed_sec, 2),
                    }
                )

        return True, None, "ace_music_v1_flash_gpu", checkpoint_id
    except Exception as exc:
        return (
            False,
            f"acemusic_cli_error:{type(exc).__name__}",
            "dsp_ace_music_v1_flash_fallback",
            checkpoint_id,
        )
    finally:
        if service_started:
            with contextlib.suppress(Exception):
                _invoke([acemusic_bin, "service", "stop", "--json"], cmd_timeout=30)
        shutil.rmtree(lib_dir, ignore_errors=True)


def _ensure_acestep_v15_core_components(
    cache_dir: Path,
    *,
    ensure_5hz_lm: bool = False,
) -> Path:
    """Ensure shared ACE-Step 1.5 `vae/` and `Qwen3-Embedding-0.6B/` (and optional 5Hz LM) exist."""
    core_dir = cache_dir / "acestep-v15-core"
    vae_dir = core_dir / "vae"
    text_dir = core_dir / "Qwen3-Embedding-0.6B"
    lm_dir = core_dir / MODAL_ACE_STEP_5HZ_LM_DIRNAME
    need_base = not (
        vae_dir.is_dir()
        and any(vae_dir.iterdir())
        and text_dir.is_dir()
        and any(text_dir.iterdir())
    )
    need_lm = bool(ensure_5hz_lm) and not (lm_dir.is_dir() and any(lm_dir.iterdir()))
    if not need_base and not need_lm:
        return core_dir

    hf_hub: Any = importlib.import_module("huggingface_hub")
    core_dir.mkdir(parents=True, exist_ok=True)
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    patterns: list[str] = []
    if need_base:
        patterns.extend(MODAL_ACE_STEP_CORE_PATTERNS)
    if need_lm:
        patterns.extend(MODAL_ACE_STEP_5HZ_LM_PATTERNS)
    _log_progress(
        "model_cache",
        f"Downloading ACE-Step 1.5 core components "
        f"(base={need_base}, 5hz_lm={need_lm}) from '{MODAL_ACE_STEP_CORE_REPO}' -> '{core_dir}'.",
    )
    hf_hub.snapshot_download(
        repo_id=MODAL_ACE_STEP_CORE_REPO,
        local_dir=str(core_dir),
        allow_patterns=patterns,
        token=token,
    )
    return core_dir


def _reinitialize_acestep_v15_nonpersistent_buffers(handler: Any) -> dict[str, int]:
    """Rebuild non-persistent RotaryEmbedding and ResidualFSQ buffers under transformers v5.

    In `transformers` v5, `from_pretrained` leaves non-persistent buffers (which are absent
    from `.safetensors` checkpoints) as uninitialized raw memory after moving off `meta`
    device, causing `NaN` latents during ACE-Step 1.5 XL Turbo diffusion.
    """
    counts = {"rotary": 0, "fsq": 0}
    try:
        torch_mod: Any = importlib.import_module("torch")
    except Exception:
        return counts

    vqp_residual_cls: Any = None
    try:
        vqp_mod: Any = importlib.import_module("vector_quantize_pytorch")
        vqp_residual_cls = getattr(vqp_mod, "ResidualFSQ", None)
    except Exception:
        vqp_residual_cls = None

    for root_model in (
        getattr(handler, "model", None),
        getattr(handler, "text_encoder", None),
        getattr(handler, "llm", None),
    ):
        if root_model is None or not hasattr(root_model, "modules"):
            continue
        root_cfg = getattr(root_model, "config", None) or getattr(handler, "config", None)
        for module in root_model.modules():
            if "RotaryEmbedding" in type(module).__name__ and hasattr(module, "inv_freq"):
                init_fn = getattr(module, "rope_init_fn", None) or getattr(
                    module, "compute_default_rope_parameters", None
                )
                mod_cfg = getattr(module, "config", None) or root_cfg
                if callable(init_fn) and mod_cfg is not None:
                    try:
                        inv_freq, scaling = init_fn(mod_cfg, module.inv_freq.device)
                    except TypeError:
                        inv_freq, scaling = init_fn(mod_cfg)
                    with torch_mod.no_grad():
                        module.inv_freq.copy_(
                            inv_freq.to(module.inv_freq.device, module.inv_freq.dtype)
                        )
                        orig_inv = getattr(module, "original_inv_freq", None)
                        if orig_inv is not None and torch_mod.is_tensor(orig_inv):
                            orig_inv.copy_(inv_freq.to(orig_inv.device, orig_inv.dtype))
                    module.attention_scaling = scaling
                    counts["rotary"] += 1
            elif (
                vqp_residual_cls is not None
                and isinstance(module, vqp_residual_cls)
                and root_cfg is not None
                and hasattr(root_cfg, "fsq_dim")
            ):
                with torch_mod.device("cpu"):
                    fresh = vqp_residual_cls(
                        dim=root_cfg.fsq_dim,
                        levels=root_cfg.fsq_input_levels,
                        num_quantizers=root_cfg.fsq_input_num_quantizers,
                    )
                with torch_mod.no_grad():
                    for (_, buf), (_, ref) in zip(
                        module.named_buffers(), fresh.named_buffers(), strict=False
                    ):
                        buf.copy_(ref.to(buf.device, buf.dtype))
                counts["fsq"] += 1

    if counts["rotary"] or counts["fsq"]:
        _log_progress(
            "model_cache",
            f"Rebuilt transformers v5 non-persistent buffers "
            f"(rotary={counts['rotary']}, fsq={counts['fsq']}).",
        )
    return counts


def _filter_supported_kwargs(target_cls: Any, raw_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by `target_cls` (dataclass or callable)."""
    if target_cls is None:
        return dict(raw_kwargs)
    try:
        if is_dataclass(target_cls):
            allowed = {f.name for f in fields(target_cls)}
            return {k: v for k, v in raw_kwargs.items() if k in allowed}
        sig = inspect.signature(target_cls)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(raw_kwargs)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in raw_kwargs.items() if k in allowed}
    except (TypeError, ValueError):
        return dict(raw_kwargs)


def _compute_simple_spectral_cosine(path_a: Path, path_b: Path) -> float | None:
    """Fast deterministic spectral + temporal-frame cosine similarity between two WAV files.

    Fuses coarse spectral-band profile cosine (weight 0.35) with RMS-normalized 24-slice
    x 8-band temporal-spectral deviation cosine (weight 0.65) over the shared active window
    (up to 60s). Identical/gain-scaled copies still score ~1.0 (triggering
    `timid_anchor_overlap`), whereas genuinely re-arranged remixes in the same genre no
    longer suffer false `timid_anchor_overlap` penalties from shared club EQ envelopes.
    """
    try:
        from packages.orchestrator.cluster_analyzer import compute_spectral_band_profile

        vec_a = np.asarray(compute_spectral_band_profile(path_a), dtype=np.float64)
        vec_b = np.asarray(compute_spectral_band_profile(path_b), dtype=np.float64)
        denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        if denom <= 1e-12:
            return None
        spec_cos = float(max(0.0, min(1.0, float(np.dot(vec_a, vec_b) / denom))))

        try:
            raw_a, sr_a = sf.read(str(path_a), dtype="float64", always_2d=True)
            raw_b, sr_b = sf.read(str(path_b), dtype="float64", always_2d=True)
            mono_a = np.nan_to_num(np.mean(raw_a, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
            mono_b = np.nan_to_num(np.mean(raw_b, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
            if sr_a <= 0 or sr_b <= 0 or mono_a.size == 0 or mono_b.size == 0:
                return spec_cos

            shared_sec = min(mono_a.size / float(sr_a), mono_b.size / float(sr_b), 60.0)
            if shared_sec < 0.5:
                return spec_cos

            len_a = max(1, round(shared_sec * float(sr_a)))
            len_b = max(1, round(shared_sec * float(sr_b)))
            seg_a = mono_a[:len_a]
            seg_b = mono_b[:len_b]

            rms_a = float(np.sqrt(np.mean(np.square(seg_a))))
            rms_b = float(np.sqrt(np.mean(np.square(seg_b))))
            if rms_a <= 1e-9 or rms_b <= 1e-9:
                return spec_cos
            seg_a = seg_a / rms_a
            seg_b = seg_b / rms_b

            n_frames = 24
            n_bands = 8
            band_edges = np.geomspace(40.0, 12000.0, num=n_bands + 1)

            def _temporal_matrix(sig: np.ndarray, sr: int) -> np.ndarray:
                mat = np.zeros((n_frames, n_bands), dtype=np.float64)
                step = max(1, sig.size // n_frames)
                win_len = min(step, 4096)
                if win_len < 64:
                    return mat
                window = np.hanning(win_len)
                freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
                masks = [
                    (freqs >= band_edges[b_idx]) & (freqs < band_edges[b_idx + 1])
                    for b_idx in range(n_bands)
                ]
                for f_idx in range(n_frames):
                    start = min(f_idx * step, max(0, sig.size - win_len))
                    chunk = sig[start : start + win_len]
                    if chunk.size < win_len:
                        chunk = np.pad(chunk, (0, win_len - chunk.size))
                    mag = np.abs(np.fft.rfft(chunk * window))
                    for b_idx, mask in enumerate(masks):
                        if np.any(mask):
                            mat[f_idx, b_idx] = float(np.log1p(np.mean(mag[mask])))
                return mat

            mat_a = _temporal_matrix(seg_a, int(sr_a))
            mat_b = _temporal_matrix(seg_b, int(sr_b))
            dev_a = (mat_a - np.mean(mat_a, axis=0, keepdims=True)).ravel()
            dev_b = (mat_b - np.mean(mat_b, axis=0, keepdims=True)).ravel()
            norm_a = float(np.linalg.norm(dev_a))
            norm_b = float(np.linalg.norm(dev_b))
            if norm_a <= 1e-9 and norm_b <= 1e-9:
                return spec_cos
            if norm_a <= 1e-9 or norm_b <= 1e-9:
                temporal_sim = 0.0
            else:
                raw_t_cos = float(np.dot(dev_a, dev_b) / (norm_a * norm_b))
                temporal_sim = float(max(0.0, min(1.0, raw_t_cos)))
            return float(max(0.0, min(1.0, 0.35 * spec_cos + 0.65 * temporal_sim)))
        except Exception:
            return spec_cos
    except Exception:
        return None


def _stage_compact_clap2_excerpt(
    src_wav: Path,
    dst_wav: Path,
    *,
    max_sec: float = 45.0,
    target_sr: int = 32000,
) -> bool:
    """Write a compact 32 kHz mono <=45s Drop 1 + Breakdown + Drop 2 highlight for Modal Volume."""
    try:
        arr, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
        if arr.size == 0 or sr <= 0:
            return False
        mono = np.mean(arr, axis=1, dtype=np.float32)
        max_samples = max(sr, round(max_sec * float(sr)))
        if mono.size > max_samples:
            # Wave 43: Stitch peak-energy Drop 1 (18s) + mid Breakdown (9s) + peak Drop 2 (18s)
            # instead of blindly slicing dead-center 45s (which often landed on the breakdown!).
            n = mono.size
            if n >= round(max_samples * 1.45):
                seg1_len = round(max_samples * 0.40)
                seg2_len = round(max_samples * 0.20)
                seg3_len = max_samples - seg1_len - seg2_len

                def _peak_window(lo_idx: int, hi_idx: int, win_len: int) -> Any:
                    lo = max(0, min(lo_idx, n - win_len))
                    hi = max(lo, min(hi_idx - win_len, n - win_len))
                    step = max(sr, win_len // 6)
                    best_s = lo
                    best_e = -1.0
                    for s in range(lo, hi + 1, step):
                        e = float(np.mean(np.square(mono[s : s + win_len])))
                        if e > best_e:
                            best_e = e
                            best_s = s
                    return mono[best_s : best_s + win_len].copy()

                s1 = _peak_window(round(n * 0.16), round(n * 0.56), seg1_len)
                mid_start = max(0, min(n - seg2_len, round(n * 0.52) - seg2_len // 2))
                s2 = mono[mid_start : mid_start + seg2_len].copy()
                s3 = _peak_window(round(n * 0.56), round(n * 0.94), seg3_len)
                xf = min(round(0.04 * sr), seg1_len // 4, seg2_len // 4, seg3_len // 4)
                if xf > 8:
                    fade_out = np.linspace(1.0, 0.0, xf, dtype=np.float32)
                    fade_in = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                    s12 = np.concatenate(
                        [s1[:-xf], s1[-xf:] * fade_out + s2[:xf] * fade_in, s2[xf:]]
                    )
                    mono = np.concatenate(
                        [s12[:-xf], s12[-xf:] * fade_out + s3[:xf] * fade_in, s3[xf:]]
                    )
                else:
                    mono = np.concatenate([s1, s2, s3])
            else:
                start = max(0, (mono.size - max_samples) // 2)
                mono = mono[start : start + max_samples]
        if int(sr) != target_sr:
            from scipy import signal as scipy_signal

            g = math.gcd(int(sr), target_sr)
            mono = np.asarray(
                scipy_signal.resample_poly(mono, target_sr // g, int(sr) // g),
                dtype=np.float32,
            )
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_wav), mono, target_sr, subtype="PCM_16", format="WAV")
        return dst_wav.is_file() and dst_wav.stat().st_size > 0
    except Exception:
        return False


def _score_candidates_via_modal_clap2_batch(
    candidate_paths: Sequence[Path],
    *,
    text_prompt: str,
    conditioning: Mapping[str, Any],
    cache_dir: Path | None = None,
    volume: Any = None,
    neural_batch_scorer: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]] | None:
    """Invoke deployed `rank_candidates_clap2` on `surgery_image` via Modal Volume staging.

    Runs strictly fail-soft so synthesis never fails if the cross-function GPU call times out
    or is unavailable offline. Stages compact 32 kHz mono excerpts into `/models_cache/staging`
    and always deletes them in `finally`.
    """
    if len(candidate_paths) <= 1:
        return None

    crate_centroid = conditioning.get("clap2_crate_centroid")
    if not crate_centroid and isinstance(conditioning.get("crate_dna"), Mapping):
        crate_centroid = conditioning["crate_dna"].get("clap2_centroid")
    kept_centroid = conditioning.get("clap2_kept_centroid")
    killed_centroid = conditioning.get("clap2_killed_centroid")
    target_genre = str(conditioning.get("target_genre") or "uk_garage")

    if neural_batch_scorer is not None:
        try:
            scorer_kwargs: dict[str, Any] = {
                "text_prompt": text_prompt,
                "crate_centroid": crate_centroid,
                "kept_centroid": kept_centroid,
                "killed_centroid": killed_centroid,
            }
            with contextlib.suppress(TypeError, ValueError):
                sig_params = inspect.signature(neural_batch_scorer).parameters
                if "target_genre" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                ):
                    scorer_kwargs["target_genre"] = target_genre
            res = neural_batch_scorer(candidate_paths, **scorer_kwargs)
            return list(res) if res else None
        except Exception as exc:
            _log_progress(
                "synthesis",
                f"Injected neural_batch_scorer failed ({type(exc).__name__}); using DSP fallback.",
            )
            return None

    if modal is None or cache_dir is None or volume is None or not (cache_dir / "clap2-l").is_dir():
        return None

    stage_id = os.urandom(6).hex()
    stage_dir = cache_dir / "staging" / f"clap2_bon_{stage_id}"
    staged_paths: list[str] = []
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        for idx, cand_path in enumerate(candidate_paths):
            dst = stage_dir / f"cand_{idx}.wav"
            if not _stage_compact_clap2_excerpt(cand_path, dst):
                return None
            staged_paths.append(str(dst))
        if hasattr(volume, "commit") and callable(volume.commit):
            volume.commit()

        t0 = time.monotonic()
        direct_fn = globals().get("rank_candidates_clap2_modal")
        if direct_fn is not None and (hasattr(direct_fn, "spawn") or hasattr(direct_fn, "remote")):
            remote_fn = direct_fn
        else:
            remote_fn = modal.Function.from_name(MODAL_APP_NAME, MODAL_CLAP2_BATCH_FUNCTION_NAME)
        call_kwargs: dict[str, Any] = {
            "volume_candidate_paths": staged_paths,
            "text_prompt": text_prompt[:320],
            "target_genre": target_genre,
            "crate_centroid": (
                list(crate_centroid) if isinstance(crate_centroid, Sequence) else None
            ),
            "kept_centroid": (list(kept_centroid) if isinstance(kept_centroid, Sequence) else None),
            "killed_centroid": (
                list(killed_centroid) if isinstance(killed_centroid, Sequence) else None
            ),
        }
        if hasattr(remote_fn, "spawn") and callable(remote_fn.spawn):
            payload = remote_fn.spawn(**call_kwargs).get(timeout=110)
        else:
            payload = remote_fn.remote(**call_kwargs)
        items = payload.get("candidates") if isinstance(payload, Mapping) else None
        if isinstance(items, list) and items:
            _log_progress(
                "synthesis",
                f"GPU CLAP2-L + TuneJury B1L (+ LAION 497) batch ranked {len(items)} candidates in "
                f"{time.monotonic() - t0:.1f}s (mode={payload.get('model_mode')}).",
            )
            return [dict(item) for item in items if isinstance(item, Mapping)]
        return None
    except Exception as exc:
        _log_progress(
            "synthesis",
            f"Modal rank_candidates_clap2 skipped ({type(exc).__name__}: {str(exc)[:140]}); "
            "falling back to local DSP+Reward Best-of-N.",
        )
        return None
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if hasattr(volume, "commit") and callable(volume.commit):
            with contextlib.suppress(Exception):
                volume.commit()


def rank_synthesis_candidates(
    candidate_paths: Sequence[Path],
    *,
    source_wav_path: Path | None = None,
    target_genre: str = "uk_garage",
    target_bpm: float | None = None,
    remix_strength: float = 0.65,
    taste_profile: Mapping[str, Any] | None = None,
    crate_dna: Mapping[str, Any] | None = None,
    text_prompt: str = "",
    cache_dir: Path | None = None,
    neural_candidate_scores: Mapping[int, Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
) -> tuple[int, Path, dict[str, Any]]:
    """Score and rank Best-of-N synthesis candidates via Neural CLAP2/TuneJury + DSP + Drift.

    Returns `(best_index, best_path, ranking_report)`.
    """
    valid_candidates = [
        (idx, Path(p))
        for idx, p in enumerate(candidate_paths)
        if Path(p).is_file() and Path(p).stat().st_size > 0
    ]
    if not valid_candidates:
        raise FileNotFoundError("No readable candidate WAVs provided to rank_synthesis_candidates")

    from packages.club_midside_master.club_finisher import (
        measure_long_horizon_drift,
        measure_psychoacoustic_ear_pleasure,
    )
    from packages.mcp_dsp_analyzer import analyze_track, audit_audio_integrity
    from packages.orchestrator.adversarial_critic import compute_audiobox_aesthetics
    from packages.orchestrator.cluster_analyzer import compute_spectral_band_profile
    from packages.orchestrator.crate_dna import compute_perceptual_eq_profile
    from packages.orchestrator.reward_engine import evaluate_three_pillar_reward
    from packages.orchestrator.taste_learner import (
        extract_dsp_signature,
        score_candidate_taste_affinity,
    )

    neural_by_idx: dict[int, Mapping[str, Any]] = {}
    if isinstance(neural_candidate_scores, Mapping):
        for k, v in neural_candidate_scores.items():
            if isinstance(v, Mapping):
                with contextlib.suppress(TypeError, ValueError):
                    neural_by_idx[int(k)] = v
    elif isinstance(neural_candidate_scores, Sequence):
        for pos, item in enumerate(neural_candidate_scores):
            if isinstance(item, Mapping):
                raw_idx = item.get("index", pos)
                try:
                    neural_by_idx[int(raw_idx)] = item
                except (TypeError, ValueError):
                    neural_by_idx[pos] = item

    has_source = (
        source_wav_path is not None
        and source_wav_path.is_file()
        and source_wav_path.stat().st_size > 0
    )

    scored_rows: list[dict[str, Any]] = []
    best_tuple: tuple[float, int, Path] | None = None
    any_neural_gpu = False
    any_laion497_gpu = False

    for orig_idx, cand_path in valid_candidates:
        integrity = audit_audio_integrity(cand_path)
        audio_arr = np.zeros((0, 2), dtype=np.float64)
        cand_sr = 0
        try:
            audio_arr, cand_sr = sf.read(str(cand_path), dtype="float64", always_2d=True)
            peak_lin = float(np.max(np.abs(audio_arr))) if audio_arr.size else 0.0
            rms_lin = float(np.sqrt(np.mean(np.square(audio_arr)))) if audio_arr.size else 0.0
            rms_db = 20.0 * math.log10(max(rms_lin, 1e-9))
            clipped_ratio = float(np.mean(np.abs(audio_arr) >= 0.999)) if audio_arr.size else 0.0
        except Exception:
            peak_lin = 0.0
            rms_db = -90.0
            clipped_ratio = 1.0

        report = analyze_track(cand_path)
        spec_vec = compute_spectral_band_profile(cand_path)
        cand_eq = compute_perceptual_eq_profile(cand_path)
        audiobox = compute_audiobox_aesthetics(cand_path, dsp_report=report)
        reward3 = evaluate_three_pillar_reward(
            cand_path,
            target_genre=target_genre,
            dsp_report=report,
            audiobox_mean=float(audiobox.mean_score),
            cache_dir=cache_dir,
        )
        anchor_sim = (
            _compute_simple_spectral_cosine(cand_path, source_wav_path)
            if has_source and source_wav_path is not None
            else None
        )

        # Measure Wave 8 Long-Horizon Drift + Wave 23 Psychoacoustic Ear-Pleasure & Evolution
        hf_drift_db = 0.0
        width_drift_pct = 0.0
        drift_penalty = 0.0
        ear_pleasure_score = 7.0
        ear_harshness = 0.0
        loop_monotony = 0.0
        ear_penalty = 0.0
        if audio_arr.size > 0 and cand_sr > 0:
            with contextlib.suppress(Exception):
                drift_rep = measure_long_horizon_drift(audio_arr, cand_sr, min_duration_sec=12.0)
                hf_drift_db = float(drift_rep.hf_air_drift_db)
                width_drift_pct = float(drift_rep.stereo_width_drift_pct)
                if hf_drift_db < -2.0:
                    drift_penalty += min(1.1, abs(hf_drift_db + 2.0) * 0.25)
                if width_drift_pct < -22.0:
                    drift_penalty += min(0.7, abs(width_drift_pct + 22.0) * 0.025)
                drift_penalty = round(min(1.8, drift_penalty), 3)
            with contextlib.suppress(Exception):
                ep_rep = measure_psychoacoustic_ear_pleasure(
                    audio_arr, cand_sr, bpm=float(report.bpm)
                )
                ear_pleasure_score = float(ep_rep.ear_pleasure_score)
                ear_harshness = float(ep_rep.ear_harshness_2p5_5khz)
                loop_monotony = float(ep_rep.loop_monotony_index)
                if ear_harshness > 0.65:
                    ear_penalty += min(0.9, (ear_harshness - 0.65) * 2.2)
                if loop_monotony > 0.96:
                    ear_penalty += min(0.8, (loop_monotony - 0.96) * 18.0)
                ear_penalty = round(min(1.5, ear_penalty), 3)

        # 1. Club physics score (0-10)
        sub_mono_score = max(0.0, min(10.0, (float(report.sub_mono_correlation_120hz) + 0.1) * 9.2))
        crest_val = float(report.crest_factor_db)
        crest_score = max(0.0, min(10.0, 10.0 - abs(crest_val - 8.2) * 1.1))
        bpm_score = 8.5
        if target_bpm is not None and target_bpm > 0.0:
            bpm_diff = min(
                abs(float(report.bpm) - float(target_bpm)),
                abs(float(report.bpm) * 2.0 - float(target_bpm)),
                abs(float(report.bpm) * 0.5 - float(target_bpm)),
            )
            bpm_score = max(0.0, min(10.0, 10.0 - bpm_diff * 0.65))
        club_physics_score = round(0.45 * sub_mono_score + 0.35 * crest_score + 0.20 * bpm_score, 3)

        # 2. Taste affinity (0.0-1.0)
        dsp_sig = extract_dsp_signature(
            report,
            spectral_profile=spec_vec,
            audiobox=audiobox.to_dict(),
            clap2_anchor_sim=anchor_sim,
        )
        taste_affinity = score_candidate_taste_affinity(
            dsp_sig,
            taste_profile,
            target_genre,
            crate_dna=crate_dna,
            candidate_band_db=cand_eq,
        )

        # 3. Transformation originality (anti-timid check)
        originality_score = 8.0
        timid_penalized = False
        if anchor_sim is not None and remix_strength >= 0.45:
            if anchor_sim > 0.94:
                originality_score = max(1.5, 8.0 - (anchor_sim - 0.94) * 90.0)
                timid_penalized = True
            else:
                originality_score = min(10.0, 7.5 + (0.94 - anchor_sim) * 8.0)

        # 4. Hard clipping / silence / Kurt6k HF crackle / Anti-static / Drift penalties
        penalty = 0.0
        penalties: list[str] = list(reward3.artifact_flags)
        if rms_db < -42.0 or peak_lin < 1e-4:
            penalty += 5.5
            if "near_silent" not in penalties:
                penalties.append("near_silent")
        if clipped_ratio > 0.01:
            penalty += min(4.0, 1.5 + clipped_ratio * 20.0)
            if "hard_clipping" not in penalties:
                penalties.append("hard_clipping")
        elif peak_lin >= 0.998:
            penalty += 1.0
            penalties.append("ceiling_hot")
        if reward3.kurt6k > 180.0:
            penalty += min(2.5, (reward3.kurt6k - 180.0) / 160.0 + 0.8)
        if timid_penalized:
            penalties.append("timid_anchor_overlap")
        if drift_penalty > 0.0:
            penalties.append("long_horizon_drift")
        if ear_penalty > 0.0:
            penalties.append("ear_fatigue_or_monotony")

        # 5. Optional GPU Neural Best-of-N signals (TuneJury B1L + LAION 497 + CLAP2-L Crate/Text)
        neural_row = neural_by_idx.get(orig_idx)
        neural_source = str(neural_row.get("source") or "") if neural_row else ""
        has_neural_signal = bool(
            neural_row is not None
            and neural_source not in ("", "deterministic_spectral_fallback")
            and (
                neural_row.get("tunejury_score") is not None
                or neural_row.get("laion_497_score") is not None
                or neural_row.get("crate_sim") is not None
                or neural_row.get("text_sim") is not None
            )
        )
        tj_val: float | None = None
        c_text_sim: float | None = None
        c_crate_sim: float | None = None
        c_taste_margin: float | None = None
        c_laion497: float | None = None
        c_laion497_top: list[str] = []
        if neural_row is not None:
            if neural_row.get("tunejury_score") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    tj_val = float(neural_row["tunejury_score"])
            if neural_row.get("text_sim") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    c_text_sim = float(neural_row["text_sim"])
            if neural_row.get("crate_sim") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    c_crate_sim = float(neural_row["crate_sim"])
            if neural_row.get("taste_margin") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    c_taste_margin = float(neural_row["taste_margin"])
            if neural_row.get("laion_497_score") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    c_laion497 = float(neural_row["laion_497_score"])
            raw_top497 = neural_row.get("laion_497_top_subgenres")
            if isinstance(raw_top497, Sequence) and not isinstance(raw_top497, (str, bytes)):
                c_laion497_top = [str(s) for s in raw_top497[:3] if str(s).strip()]

        if not integrity.passed:
            if integrity.is_static_or_noise and "static_or_white_noise" not in penalties:
                penalties.append("static_or_white_noise")
            for reason in integrity.failure_reasons:
                if reason not in penalties:
                    penalties.append(reason)
            composite = 0.0
        elif has_neural_signal:
            any_neural_gpu = True
            tunejury_10 = tj_val if tj_val is not None else float(audiobox.mean_score)
            clap2_text_10 = (c_text_sim * 10.0) if c_text_sim is not None else 7.0
            margin_10 = (
                max(0.0, min(10.0, (0.5 + c_taste_margin) * 10.0))
                if c_taste_margin is not None
                else None
            )
            if c_crate_sim is not None and margin_10 is not None:
                neural_crate_taste_10 = 0.65 * (c_crate_sim * 10.0) + 0.35 * margin_10
            elif c_crate_sim is not None:
                neural_crate_taste_10 = c_crate_sim * 10.0
            elif margin_10 is not None:
                neural_crate_taste_10 = margin_10
            else:
                neural_crate_taste_10 = taste_affinity * 10.0

            if c_laion497 is not None:
                any_laion497_gpu = True
                laion_genre_delta = 0.0
                if c_laion497_top and target_genre in (
                    "uk_garage",
                    "speed_garage",
                    "bassline",
                    "tech_house",
                ):
                    top_joined = " | ".join(s.lower() for s in c_laion497_top)
                    if re.search(
                        r"\b(?:dubstep|brostep|riddim|trap|lo-fi|ambient|downtempo)\b",
                        top_joined,
                    ):
                        laion_genre_delta -= 1.5
                        if "laion497_dubstep_or_offgenre_drift" not in penalties:
                            penalties.append("laion497_dubstep_or_offgenre_drift")
                    elif re.search(
                        r"\b(?:uk garage|speed garage|garage|bassline|tech house|house|2-step)\b",
                        top_joined,
                    ):
                        laion_genre_delta += 0.5
                raw_neural_score = (
                    0.24 * tunejury_10
                    + 0.15 * c_laion497
                    + 0.15 * neural_crate_taste_10
                    + 0.09 * clap2_text_10
                    + 0.15 * club_physics_score
                    + 0.08 * ear_pleasure_score
                    + 0.07 * float(reward3.composite_reward_score)
                    + 0.07 * originality_score
                    + laion_genre_delta
                    - penalty
                    - drift_penalty
                    - ear_penalty
                )
            else:
                raw_neural_score = (
                    0.28 * tunejury_10
                    + 0.17 * neural_crate_taste_10
                    + 0.11 * clap2_text_10
                    + 0.16 * club_physics_score
                    + 0.08 * ear_pleasure_score
                    + 0.11 * float(reward3.composite_reward_score)
                    + 0.09 * originality_score
                    - penalty
                    - drift_penalty
                    - ear_penalty
                )
            composite = round(max(0.0, min(10.0, raw_neural_score)), 3)
        else:
            composite = round(
                max(
                    0.0,
                    min(
                        10.0,
                        0.20 * club_physics_score
                        + 0.10 * ear_pleasure_score
                        + 0.30 * float(reward3.composite_reward_score)
                        + 0.09 * float(audiobox.mean_score)
                        + 0.20 * (taste_affinity * 10.0)
                        + 0.11 * originality_score
                        - penalty
                        - drift_penalty
                        - ear_penalty,
                    ),
                ),
                3,
            )
        row: dict[str, Any] = {
            "candidate_index": orig_idx,
            "composite_score": composite,
            "integrity_passed": integrity.passed,
            "integrity_failures": list(integrity.failure_reasons),
            "club_physics_score": club_physics_score,
            "ear_pleasure_score": round(ear_pleasure_score, 2),
            "ear_harshness_2p5_5khz": round(ear_harshness, 4),
            "loop_monotony_index": round(loop_monotony, 4),
            "audiobox_mean": float(audiobox.mean_score),
            "subgenre_aesthetic_score": reward3.subgenre_aesthetic_score,
            "songeval_score": reward3.songeval_score,
            "kurt6k": reward3.kurt6k,
            "hf_air_ratio": reward3.hf_air_ratio,
            "taste_affinity": taste_affinity,
            "crate_eq_db": cand_eq,
            "originality_score": round(originality_score, 3),
            "hf_drift_db": round(hf_drift_db, 2),
            "width_drift_pct": round(width_drift_pct, 2),
            "drift_penalty": drift_penalty,
            "rms_db": round(rms_db, 2),
            "clipped_ratio": round(clipped_ratio, 5),
            "penalties": penalties,
            "bpm": round(float(report.bpm), 2),
            "sub_mono_corr": round(float(report.sub_mono_correlation_120hz), 4),
            "crest_factor_db": round(crest_val, 2),
        }
        if has_neural_signal:
            row["neural_source"] = neural_source
            if tj_val is not None:
                row["tunejury_score"] = round(tj_val, 2)
            if c_laion497 is not None:
                row["laion_497_score"] = round(c_laion497, 2)
            if c_laion497_top:
                row["laion_497_top_subgenres"] = c_laion497_top
            if c_text_sim is not None:
                row["clap2_text_sim"] = round(c_text_sim, 4)
            if c_crate_sim is not None:
                row["clap2_crate_sim"] = round(c_crate_sim, 4)
            if c_taste_margin is not None:
                row["clap2_taste_margin"] = round(c_taste_margin, 4)
        scored_rows.append(row)
        if best_tuple is None or composite > best_tuple[0]:
            best_tuple = (composite, orig_idx, cand_path)

    assert best_tuple is not None
    best_score, best_idx, best_path = best_tuple
    ranking_mode = (
        "clap2_l_tunejury_497_gpu"
        if any_laion497_gpu
        else ("clap2_l_tunejury_gpu" if any_neural_gpu else "dsp_reward_offline")
    )
    ranking_report = {
        "num_candidates": len(scored_rows),
        "selected_index": best_idx,
        "selected_score": best_score,
        "ranking_mode": ranking_mode,
        "target_genre": target_genre,
        "prompt_excerpt": text_prompt[:120],
        "candidates": scored_rows,
    }
    return best_idx, best_path, ranking_report


def _extract_audio_entry_to_wav(audio_item: Any, dest_path: Path) -> bool:
    """Copy or write a single ACE-Step `result.audios` item to `dest_path`."""
    saved_path_raw = (
        str(audio_item.get("path") or "").strip() if isinstance(audio_item, dict) else ""
    )
    if (
        saved_path_raw
        and Path(saved_path_raw).is_file()
        and Path(saved_path_raw).stat().st_size > 0
    ):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved_path_raw, dest_path)
        return True
    if isinstance(audio_item, dict) and audio_item.get("tensor") is not None:
        audio_tensor = audio_item["tensor"]
        sr_out = int(audio_item.get("sample_rate") or 48000)
        arr = np.asarray(
            audio_tensor.detach().cpu().float().numpy()
            if hasattr(audio_tensor, "detach")
            else audio_tensor,
            dtype=np.float32,
        )
        if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest_path), arr, sr_out, subtype="PCM_24")
        return dest_path.is_file() and dest_path.stat().st_size > 0
    return False


def _remap_diffusers_dit_state_dict_to_native(
    raw_sd: Mapping[str, Any],
) -> dict[str, Any]:
    """Map diffusers `AceStepTransformer1DModel` keys 1:1 onto native `handler.model.decoder`."""
    remapped: dict[str, Any] = {}
    for raw_key, tensor in raw_sd.items():
        key = str(raw_key)
        if key.startswith("model."):
            key = key[len("model.") :]
        if key.startswith("decoder."):
            key = key[len("decoder.") :]
        if key.startswith("proj_in_conv."):
            key = "proj_in.1." + key[len("proj_in_conv.") :]
        elif key.startswith("proj_out_conv."):
            key = "proj_out.1." + key[len("proj_out_conv.") :]
        key = (
            key.replace(".to_q.", ".q_proj.")
            .replace(".to_k.", ".k_proj.")
            .replace(".to_v.", ".v_proj.")
            .replace(".to_out.0.", ".o_proj.")
            .replace(".norm_q.", ".q_norm.")
            .replace(".norm_k.", ".k_norm.")
        )
        remapped[key] = tensor
    return remapped


def _apply_jukebox_12_dit_overlay(handler: Any, dit_pt_path: Path) -> tuple[int, int]:
    """Overlay `dit/dit_full_bf16.pt` MixGRPO weights onto `handler.model.decoder`."""
    torch_mod: Any = importlib.import_module("torch")
    loaded = torch_mod.load(str(dit_pt_path), map_location="cpu", weights_only=False)
    if isinstance(loaded, Mapping) and isinstance(loaded.get("state_dict"), Mapping):
        raw_sd: Mapping[str, Any] = loaded["state_dict"]
    elif isinstance(loaded, Mapping):
        raw_sd = loaded
    else:
        raise RuntimeError(
            f"Unsupported Jukebox 1.2 DiT checkpoint format: {type(loaded).__name__}"
        )

    remapped = _remap_diffusers_dit_state_dict_to_native(raw_sd)
    model_obj = getattr(handler, "model", None)
    if model_obj is None:
        raise RuntimeError("AceStepHandler has no initialized .model attribute for Jukebox overlay")
    target = getattr(model_obj, "decoder", model_obj)
    target_sd = target.state_dict()
    total_params = len(target_sd)
    if total_params == 0:
        raise RuntimeError("Target ACE-Step decoder has empty state_dict")

    filtered: dict[str, Any] = {}
    for key, ref_tensor in target_sd.items():
        cand = remapped.get(key)
        if cand is None:
            continue
        if (
            hasattr(cand, "shape")
            and hasattr(ref_tensor, "shape")
            and cand.shape != ref_tensor.shape
        ):
            continue
        if hasattr(cand, "to") and hasattr(ref_tensor, "dtype") and hasattr(ref_tensor, "device"):
            cand = cand.to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        filtered[key] = cand

    matched = len(filtered)
    ratio = float(matched) / float(total_params)
    _log_progress(
        "model_cache",
        f"Jukebox 1.2 DiT overlay matched {matched}/{total_params} decoder tensors "
        f"({ratio * 100.0:.1f}%) from '{dit_pt_path.name}'.",
    )
    if ratio < 0.80:
        raise RuntimeError(
            f"Jukebox 1.2 DiT overlay matched only {matched}/{total_params} tensors "
            f"({ratio * 100.0:.1f}% < 80% threshold); refusing unpatched execution."
        )
    target.load_state_dict(filtered, strict=False)
    return matched, total_params


def _condense_acestep_dit_caption(prompt: str, *, max_chars: int = 560) -> str:
    """Condense verbose SCAPs/multi-clause prompts to <= max_chars so `# Metas` never truncates.

    Upstream ACE-Step 1.5 `conditioning_text.py` tokenizes `SFT_GEN_PROMPT` with
    `truncation=True, max_length=256`. Keeping the caption concise (~100-140 tokens)
    guarantees `# Metas` (`bpm`, `keyscale`, `timesignature`, `duration`) stays intact.
    """
    raw = str(prompt or "").strip()
    if not raw:
        return (
            "UK garage club track 132 BPM, punchy drums, warm mono sub-bass, clean studio master."
        )

    # Strip SCAPs section headers so token budget goes to sonic/musical descriptors.
    cleaned = re.sub(
        r"\[(?:GLOBAL_METADATA|VOCAL_DETAILS|SECTION_ARRANGEMENT_EVOLUTION)\]\s*",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Deduplicate pipe-separated clauses while preserving producer creative prompt priority.
    raw_clauses = [part.strip(" ;,.") for part in cleaned.split("|") if part.strip(" ;,.")]
    deduped: list[str] = []
    seen_lower: set[str] = set()
    for clause in raw_clauses:
        key = clause.lower()
        if key in seen_lower:
            continue
        # Skip if already a substring of an earlier kept clause
        if any(key in prev for prev in seen_lower):
            continue
        seen_lower.add(key)
        deduped.append(clause)

    joined = ". ".join(deduped) if deduped else cleaned
    joined = re.sub(r"\s+", " ", joined).strip()
    if len(joined) <= max_chars:
        return joined

    # Trim cleanly on sentence/clause boundary inside max_chars (preserving lead & tail cues)
    truncated = joined[:max_chars]
    for sep in (". ", "; ", ", ", " "):
        cut = truncated.rfind(sep)
        if cut >= int(max_chars * 0.65):
            return truncated[:cut].strip(" ,;.")
    return truncated.strip(" ,;.")


def _generate_5hz_lm_audio_codes(
    *,
    effective_engine: str,
    model_dir: Path,
    core_dir: Path,
    checkpoints_dir: Path,
    caption: str,
    lyrics: str,
    negative_prompt: str,
    duration_sec: float,
    bpm: int | None,
    keyscale: str,
    num_candidates: int,
) -> str | list[str] | None:
    """Run Phase-1 5Hz Semantic Composer LM sequentially, then unload BEFORE DiT loads.

    Keeps peak VRAM safely under 24 GB on L4/A10G while giving `text2music` genuine
    intro/verse/build/drop/breakdown/outro musical arrangement structure.
    """
    lm_source_dir: Path | None = None
    lm_dirname = ""
    if (
        effective_engine == "humaneness_jukebox_12"
        and (model_dir / "lm_4b").is_dir()
        and any((model_dir / "lm_4b").iterdir())
    ):
        lm_source_dir = model_dir / "lm_4b"
        lm_dirname = "acestep-5Hz-lm-jukebox-4B"
    elif (core_dir / MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME).is_dir() and any(
        (core_dir / MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME).iterdir()
    ):
        lm_source_dir = core_dir / MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME
        lm_dirname = MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME
    elif (core_dir / MODAL_ACE_STEP_5HZ_LM_DIRNAME).is_dir() and any(
        (core_dir / MODAL_ACE_STEP_5HZ_LM_DIRNAME).iterdir()
    ):
        lm_source_dir = core_dir / MODAL_ACE_STEP_5HZ_LM_DIRNAME
        lm_dirname = MODAL_ACE_STEP_5HZ_LM_DIRNAME

    if lm_source_dir is None:
        return None

    try:
        llm_mod: Any = importlib.import_module("acestep.llm_inference")
        llm_cls: Any = getattr(llm_mod, "LLMHandler", None)
        if llm_cls is None:
            return None
    except ImportError:
        return None

    staged_lm = checkpoints_dir / lm_dirname
    if not staged_lm.exists():
        staged_lm.symlink_to(lm_source_dir.resolve(), target_is_directory=True)

    llm_handler: Any = None
    try:
        _log_progress(
            "synthesis",
            f"Phase-1 5Hz Semantic Composer LM '{lm_dirname}' generating {duration_sec:g}s "
            f"arrangement codes (candidates={num_candidates}).",
        )
        llm_handler = llm_cls()
        init_kwargs = _filter_supported_kwargs(
            llm_handler.initialize,
            {
                "checkpoint_dir": str(checkpoints_dir),
                "lm_model_path": lm_dirname,
                "backend": "pt",
                "device": "cuda",
                "offload_to_cpu": True,
            },
        )
        lm_status, lm_ok = llm_handler.initialize(**init_kwargs)
        if not lm_ok:
            _log_progress(
                "synthesis",
                f"5Hz LM init skipped ({str(lm_status)[:160]}); continuing DiT-only.",
            )
            return None

        _reinitialize_acestep_v15_nonpersistent_buffers(llm_handler)
        user_meta: dict[str, Any] = {
            "duration": max(15, round(float(duration_sec))),
            "timesignature": "4",
        }
        if bpm is not None and 60 <= bpm <= 200:
            user_meta["bpm"] = int(bpm)
        if keyscale:
            user_meta["keyscale"] = keyscale

        gen_kwargs = _filter_supported_kwargs(
            llm_handler.generate_with_stop_condition,
            {
                "caption": caption,
                "lyrics": lyrics,
                "infer_type": "llm_dit",
                "temperature": 0.80,
                "top_p": 0.92,
                "cfg_scale": 2.3,
                "negative_prompt": negative_prompt or "NO USER INPUT",
                "target_duration": float(duration_sec),
                "user_metadata": user_meta,
                "use_cot_caption": False,
                "use_cot_language": False,
                "use_cot_metas": False,
                "use_constrained_decoding": True,
                "batch_size": max(1, int(num_candidates)),
            },
        )
        lm_res = llm_handler.generate_with_stop_condition(**gen_kwargs)
        if not isinstance(lm_res, Mapping) or not lm_res.get("success"):
            err_detail = str(
                lm_res.get("error", "lm_generation_failed")
                if isinstance(lm_res, Mapping)
                else "lm_invalid_result"
            )
            _log_progress(
                "synthesis",
                f"5Hz LM generation skipped ({err_detail[:160]}); continuing DiT-only.",
            )
            return None

        raw_codes = lm_res.get("audio_codes")
        if isinstance(raw_codes, list):
            cleaned_list = [str(c).strip() for c in raw_codes if str(c).strip()]
            if not cleaned_list:
                return None
            _log_progress(
                "synthesis",
                f"5Hz LM generated {len(cleaned_list)} audio-code sequence(s) "
                f"(len[0]={len(cleaned_list[0])} chars).",
            )
            if num_candidates <= 1:
                return cleaned_list[0]
            if len(cleaned_list) == num_candidates:
                return cleaned_list
            return cleaned_list[0]
        code_str = str(raw_codes or "").strip()
        if not code_str:
            return None
        _log_progress(
            "synthesis",
            f"5Hz LM generated 1 audio-code sequence (len={len(code_str)} chars).",
        )
        return code_str
    except Exception as lm_exc:
        _log_progress(
            "synthesis",
            f"5Hz LM pre-pass failed ({type(lm_exc).__name__}: {str(lm_exc)[:160]}); "
            "falling back cleanly to DiT-only.",
        )
        return None
    finally:
        if llm_handler is not None:
            unload_fn = getattr(llm_handler, "unload", None)
            if callable(unload_fn):
                with contextlib.suppress(Exception):
                    unload_fn()
            llm_handler = None
        gc.collect()
        with contextlib.suppress(Exception):
            torch_mod_cleanup: Any = importlib.import_module("torch")
            if bool(torch_mod_cleanup.cuda.is_available()):
                torch_mod_cleanup.cuda.empty_cache()
                torch_mod_cleanup.cuda.synchronize()


def _slice_cover_source_window(
    source_wav_path: Path,
    dest_wav_path: Path,
    max_duration_sec: float,
) -> tuple[Path, float, float]:
    """Trim a long remix source to its highest-energy ``max_duration_sec`` core window.

    ACE-Step 1.5 ``cover`` mode sizes diffusion latents from ``src_audio`` length rather
    than ``duration`` — slicing 5+ minute DJ Extended Mixes to the peak-energy core
    prevents 24 GB L4 VRAM OOM while skipping sparse 16-bar beat-match intros.
    """
    info = sf.info(str(source_wav_path))
    src_dur = float(info.duration or 0.0)
    if max_duration_sec <= 0.0 or src_dur <= max_duration_sec + 1.0:
        return source_wav_path, src_dur, 0.0

    audio, sr = sf.read(str(source_wav_path), dtype="float32", always_2d=True)
    if audio.shape[0] == 0 or sr <= 0:
        return source_wav_path, src_dur, 0.0

    total_samples = int(audio.shape[0])
    target_samples = min(total_samples, max(sr, round(max_duration_sec * sr)))
    if total_samples <= target_samples:
        return source_wav_path, float(total_samples) / float(sr), 0.0

    mono = np.mean(audio.astype(np.float64), axis=1)
    n_secs = max(1, total_samples // sr)
    trimmed = mono[: n_secs * sr].reshape(n_secs, sr)
    sec_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)

    win_secs = max(1, min(n_secs, round(max_duration_sec)))
    max_start_sec = max(0, n_secs - win_secs)
    min_start_sec = int(min(src_dur * 0.10, float(max_start_sec)))

    best_start_sec = min_start_sec
    best_energy = -1.0
    step_sec = 2 if (max_start_sec - min_start_sec) >= 4 else 1
    for candidate_sec in range(min_start_sec, max_start_sec + 1, step_sec):
        energy = float(np.sum(sec_rms[candidate_sec : candidate_sec + win_secs]))
        if energy > best_energy:
            best_energy = energy
            best_start_sec = candidate_sec

    start_sample = min(best_start_sec * sr, total_samples - target_samples)
    window = np.array(audio[start_sample : start_sample + target_samples], dtype=np.float32)

    fade_in_samples = min(round(0.25 * sr), window.shape[0] // 4)
    if fade_in_samples > 1:
        ramp_in = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_samples)))).astype(
            np.float32
        )
        window[:fade_in_samples] *= ramp_in[:, None]

    fade_out_samples = min(round(0.40 * sr), window.shape[0] // 4)
    if fade_out_samples > 1:
        ramp_out = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_samples)))).astype(
            np.float32
        )
        window[-fade_out_samples:] *= ramp_out[:, None]

    dest_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav_path), window, sr, subtype="PCM_24", format="WAV")
    return dest_wav_path, float(window.shape[0]) / float(sr), float(start_sample) / float(sr)


def _run_acestep_v15_handler(
    *,
    model_dir: Path,
    cache_dir: Path,
    source_wav_path: Path,
    output_wav_path: Path,
    prompt: str,
    duration_sec: float,
    checkpoint_id: str,
    routed_flash_to_xl_turbo: bool,
    has_source_audio: bool,
    retake_at_sec: float | None,
    remix_strength: float,
    lora_path: Path | None,
    lora_scale: float,
    conditioning: Mapping[str, Any] | None = None,
    reference_wav_path: Path | None = None,
    ranking_out: dict[str, Any] | None = None,
    effective_engine: str = "ace_step_15_xl",
    repaint_end_sec: float | None = None,
    volume: Any = None,
) -> tuple[bool, str | None, str, str] | None:
    """Run official ACE-Step 1.5 (`acestep.handler.AceStepHandler` + `generate_music`).

    Supports sequential Phase-1 5Hz Composer LM (`acestep-5Hz-lm-1.7B` / Jukebox `lm_4b`),
    condensed captions preserving `# Metas` inside the 256-token budget, stable ODE+APG
    diffusion (`use_adg=False`), Best-of-N (`batch_size` 1..4) neural+taste reranking, and a
    hard post-generation anti-static integrity gate with one automatic safe retry.
    """
    try:
        handler_mod: Any = importlib.import_module("acestep.handler")
        inference_mod: Any = importlib.import_module("acestep.inference")
        handler_cls: Any = getattr(handler_mod, "AceStepHandler", None)
        params_cls: Any = getattr(inference_mod, "GenerationParams", None)
        config_cls: Any = getattr(inference_mod, "GenerationConfig", None)
        generate_fn: Any = getattr(inference_mod, "generate_music", None)
        if None in (handler_cls, params_cls, config_cls, generate_fn):
            return None
    except ImportError:
        return None

    from packages.mcp_dsp_analyzer import audit_audio_integrity

    cond = dict(conditioning or {})
    dit_pt_path = model_dir / "dit" / "dit_full_bf16.pt"
    is_jukebox_overlay = (
        effective_engine == "humaneness_jukebox_12"
        and dit_pt_path.is_file()
        and not (model_dir / "config.json").is_file()
    )
    is_sft_cfg_model = effective_engine in ("ace_step_15_xl_sft", "ace_step_15_xl_base")
    requested_sampler = str(cond.get("sampler_mode") or "").strip().lower()
    use_heun_ode = is_sft_cfg_model and (
        requested_sampler == "heun"
        or (
            requested_sampler != "euler"
            and str(cond.get("quality_mode") or "").strip().lower() == "master"
        )
    )

    try:
        num_candidates = max(1, min(4, int(cond.get("num_candidates") or 1)))
    except (TypeError, ValueError):
        num_candidates = 1
    q_mode = str(cond.get("quality_mode") or "").strip().lower()
    if use_heun_ode:
        # 2nd-order Heun evaluates 2 NFE per step; 28 Heun steps = 56 Euler-equivalent NFEs
        # with substantially sharper kick/hat transients and less high-frequency diffusion blur.
        default_steps = 28
    elif is_sft_cfg_model:
        default_steps = {"fast": 40, "studio": 50, "master": 56}.get(q_mode, 44)
    elif is_jukebox_overlay:
        default_steps = {"fast": 40, "studio": 52, "master": 56}.get(q_mode, 48)
    else:
        default_steps = {"fast": 8, "studio": 10, "master": 12}.get(q_mode, 8)
    try:
        raw_steps = int(cond.get("inference_steps") or default_steps)
    except (TypeError, ValueError):
        raw_steps = default_steps
    if use_heun_ode:
        inference_steps = max(20, min(36, raw_steps if 20 <= raw_steps <= 36 else default_steps))
    elif is_sft_cfg_model:
        inference_steps = max(32, min(60, raw_steps if raw_steps >= 32 else default_steps))
    elif is_jukebox_overlay:
        inference_steps = max(36, min(60, raw_steps if raw_steps >= 36 else default_steps))
    else:
        inference_steps = max(8, min(16, raw_steps))

    requested_task_type = str(cond.get("task_type") or "").strip().lower()
    wants_complete_from_vocal = has_source_audio and (
        bool(cond.get("complete_from_vocal")) or requested_task_type == "complete"
    )
    wants_cover_nofsq = has_source_audio and (
        bool(cond.get("cover_nofsq"))
        or requested_task_type == "cover-nofsq"
        or (
            retake_at_sec is None
            and not wants_complete_from_vocal
            and requested_task_type in ("", "cover")
            and float(remix_strength) <= 0.55
        )
    )
    if retake_at_sec is not None and has_source_audio:
        task_type = "repaint"
        # Surgical weak-section repair runs single-candidate and <=32 steps on SFT/Jukebox
        # so Modal finishes cleanly (~90-140s) well inside the 560s remote timeout.
        num_candidates = 1
        if is_sft_cfg_model or is_jukebox_overlay:
            inference_steps = min(inference_steps, 32)
    elif wants_complete_from_vocal and effective_engine == "ace_step_15_xl_base":
        task_type = "complete"
    elif wants_cover_nofsq:
        task_type = "cover-nofsq"
    elif has_source_audio:
        task_type = "cover"
    else:
        task_type = "text2music"

    clean_prompt = str(prompt or "UK garage club remix 134 BPM").strip()[:2000]
    dit_caption = _condense_acestep_dit_caption(clean_prompt, max_chars=560)
    negative_prompt = str(cond.get("negative_prompt") or "").strip()[:600]
    guidance_method = str(cond.get("guidance_method") or "apg").strip().lower()
    raw_lyrics = str(cond.get("lyrics") or "").strip()
    is_inst = bool(cond.get("instrumental", not bool(raw_lyrics)))
    if raw_lyrics and not is_inst:
        from packages.orchestrator.hit_dna import simplify_bracket_tags_for_acestep

        resolved_lyrics = simplify_bracket_tags_for_acestep(raw_lyrics) or "[Instrumental]"
    elif is_inst and task_type == "text2music":
        # Wave 39: Bare structural section tags give Phase-1 5Hz Composer LM real
        # club phrasing (Intro -> Build -> Drop 1 -> Breakdown -> Drop 2 -> Outro)
        # while explicitly anchoring drops as instrumental.
        resolved_lyrics = (
            "[Intro]\n[Instrumental]\n\n[Build]\n\n[Drop 1]\n[Instrumental]\n\n"
            "[Breakdown]\n\n[Drop 2]\n[Instrumental]\n\n[Outro]\n[Instrumental]"
        )
    else:
        resolved_lyrics = "[Instrumental]"

    raw_bpm = cond.get("bpm")
    bpm_int: int | None = None
    if raw_bpm is not None:
        try:
            parsed_bpm = round(float(raw_bpm))
            if 60 <= parsed_bpm <= 200:
                bpm_int = parsed_bpm
        except (TypeError, ValueError):
            bpm_int = None

    keyscale = str(cond.get("key_musical") or "").strip()
    if not keyscale and cond.get("key_camelot"):
        try:
            from packages.orchestrator.prompt_compiler import camelot_to_musical_key

            keyscale = camelot_to_musical_key(str(cond["key_camelot"]))
        except Exception:
            keyscale = ""

    staged_root = Path(tempfile.mkdtemp(prefix="acestep_v15_stage_"))
    try:
        core_dir = _ensure_acestep_v15_core_components(cache_dir)
        checkpoints_dir = staged_root / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if is_jukebox_overlay:
            base_xl_dir = _resolve_engine_cache_dir("ace_step_15_xl", cache_dir)
            if not base_xl_dir.is_dir() or not (base_xl_dir / "config.json").is_file():
                return (
                    False,
                    "jukebox_base_acestep_missing",
                    "dsp_club_conditioning_warmup_fallback",
                    checkpoint_id,
                )
            config_name = "humaneness-jukebox-1.2"
            staged_ckpt = checkpoints_dir / config_name
            staged_ckpt.mkdir(parents=True, exist_ok=True)
            for entry in base_xl_dir.iterdir():
                if entry.name == "config.json":
                    continue
                (staged_ckpt / entry.name).symlink_to(
                    entry.resolve(), target_is_directory=entry.is_dir()
                )
            base_cfg = json.loads((base_xl_dir / "config.json").read_text(encoding="utf-8"))
            base_cfg["is_turbo"] = False
            base_cfg["model_version"] = "base"
            (staged_ckpt / "config.json").write_text(
                json.dumps(base_cfg, indent=2), encoding="utf-8"
            )
        else:
            config_name = model_dir.name or (
                "acestep-v15-xl-sft" if is_sft_cfg_model else "acestep-v15-xl-turbo"
            )
            (checkpoints_dir / config_name).symlink_to(
                model_dir.resolve(), target_is_directory=True
            )
        scragvae_dir = core_dir / "scragvae"
        use_scragvae = (
            scragvae_dir.is_dir()
            and (scragvae_dir / "config.json").is_file()
            and any(scragvae_dir.glob("*.safetensors"))
        )
        vae_source_dir = scragvae_dir if use_scragvae else (core_dir / "vae")
        (checkpoints_dir / "vae").symlink_to(vae_source_dir.resolve(), target_is_directory=True)
        (checkpoints_dir / "Qwen3-Embedding-0.6B").symlink_to(
            (core_dir / "Qwen3-Embedding-0.6B").resolve(), target_is_directory=True
        )

        # Phase 1: Sequential 5Hz Semantic Composer LM for text2music (unloaded before DiT init!)
        handler_t0 = time.monotonic()
        raw_handler_wall = cond.get("acestep_max_wall_sec")
        default_handler_wall = 285.0 if (is_sft_cfg_model or is_jukebox_overlay) else 340.0
        try:
            max_handler_wall_sec = (
                max(0.0, float(raw_handler_wall))
                if raw_handler_wall is not None
                else default_handler_wall
            )
        except (TypeError, ValueError):
            max_handler_wall_sec = default_handler_wall

        lm_audio_codes: str | list[str] | None = None
        if task_type == "text2music":
            if is_sft_cfg_model and float(duration_sec) >= 145.0:
                lm_num_cands = 1
            elif is_jukebox_overlay or is_sft_cfg_model:
                lm_num_cands = min(num_candidates, 2)
            else:
                lm_num_cands = num_candidates
            lm_audio_codes = _generate_5hz_lm_audio_codes(
                effective_engine=effective_engine,
                model_dir=model_dir,
                core_dir=core_dir,
                checkpoints_dir=checkpoints_dir,
                caption=dit_caption,
                lyrics=resolved_lyrics,
                negative_prompt=negative_prompt,
                duration_sec=float(duration_sec),
                bpm=bpm_int,
                keyscale=keyscale,
                num_candidates=lm_num_cands,
            )

        _log_progress(
            "model_cache",
            f"Initializing ACE-Step 1.5 AceStepHandler for '{checkpoint_id}' "
            f"(config_path={config_name}, jukebox_overlay={is_jukebox_overlay}, "
            f"sft_cfg={is_sft_cfg_model}, vae={'scragvae_mit' if use_scragvae else 'official'}, "
            f"5hz_lm={bool(lm_audio_codes)}, "
            f"remix_strength={remix_strength:g}, candidates={num_candidates}, "
            f"steps={inference_steps}, ref_timbre={bool(reference_wav_path)}, "
            f"lora={lora_path.name if lora_path else 'none'}).",
        )
        handler = handler_cls()
        patched_vqp_inits: list[tuple[Any, Any]] = []
        try:
            torch_mod_vqp: Any = importlib.import_module("torch")
            vqp_mod: Any = importlib.import_module("vector_quantize_pytorch")
            for cls_name in ("ResidualFSQ", "FSQ"):
                vqp_cls = getattr(vqp_mod, cls_name, None)
                if vqp_cls is not None and "__init__" in getattr(vqp_cls, "__dict__", {}):
                    orig_vqp_init = vqp_cls.__dict__["__init__"]

                    def _make_cpu_init(fn: Any) -> Any:
                        def _cpu_init(self: Any, *args: Any, **kwargs: Any) -> Any:
                            with torch_mod_vqp.device("cpu"):
                                return fn(self, *args, **kwargs)

                        return _cpu_init

                    vqp_cls.__init__ = _make_cpu_init(orig_vqp_init)
                    patched_vqp_inits.append((vqp_cls, orig_vqp_init))
        except Exception:
            for vqp_cls, orig_vqp_init in patched_vqp_inits:
                vqp_cls.__init__ = orig_vqp_init
            patched_vqp_inits.clear()

        try:
            init_status, init_ok = handler.initialize_service(
                project_root=str(staged_root),
                config_path=config_name,
                device="cuda",
                use_flash_attention=False,
                compile_model=False,
                offload_to_cpu=False,
                use_mlx_dit=False,
            )
        finally:
            for vqp_cls, orig_vqp_init in patched_vqp_inits:
                vqp_cls.__init__ = orig_vqp_init
        if not init_ok:
            return (
                False,
                f"acestep_v15_init_failed:{str(init_status)[:200]}",
                "dsp_club_conditioning_warmup_fallback",
                checkpoint_id,
            )

        _reinitialize_acestep_v15_nonpersistent_buffers(handler)
        if is_jukebox_overlay:
            _apply_jukebox_12_dit_overlay(handler, dit_pt_path)

        lora_telemetry: dict[str, Any] = {}
        lora_active_ok = False
        if lora_path is not None and float(lora_scale) > 0.0:
            add_lora = getattr(handler, "add_lora", None) or getattr(handler, "load_lora", None)
            lora_ok = False
            if callable(add_lora):
                try:
                    lora_msg = add_lora(str(lora_path))
                    lora_ok = not (isinstance(lora_msg, str) and lora_msg.strip().startswith("❌"))
                    if lora_ok:
                        lora_active_ok = True
                        set_use_lora = getattr(handler, "set_use_lora", None)
                        if callable(set_use_lora):
                            set_use_lora(True)
                        set_scale = getattr(handler, "set_lora_scale", None)
                        if callable(set_scale):
                            set_scale(float(lora_scale))
                        _log_progress(
                            "model_cache",
                            f"ACE-Step 1.5 LoRA '{lora_path.name}' ACTIVE at "
                            f"scale={float(lora_scale):.2f}: {lora_msg}",
                        )
                    else:
                        _log_progress(
                            "model_cache",
                            f"ACE-Step 1.5 LoRA '{lora_path.name}' load returned failure "
                            f"({lora_msg}); continuing with base XL checkpoint.",
                        )
                except Exception as lora_exc:
                    lora_ok = False
                    _log_progress(
                        "model_cache",
                        f"ACE-Step 1.5 LoRA load skipped ({type(lora_exc).__name__}: {lora_exc}); "
                        "continuing with base XL checkpoint.",
                    )
            lora_telemetry = {
                "lora_loaded_ok": bool(lora_ok),
                "lora_adapter_name": lora_path.name,
                "lora_scale": round(float(lora_scale), 3),
            }
            if ranking_out is not None:
                ranking_out.update(lora_telemetry)
        elif lora_path is not None and float(lora_scale) <= 0.0:
            set_use_lora = getattr(handler, "set_use_lora", None)
            if callable(set_use_lora):
                with contextlib.suppress(Exception):
                    set_use_lora(False)

        # Map cover strength cleanly by task_type:
        # - text2music + 5Hz LM codes -> 0.72 (stronger 4B LM anti-dubstep & club structure anchor)
        # - text2music DiT-only -> 1.0 (avoid mid-diffusion context switching)
        # - cover/repaint -> inverse map of remix_strength (higher = bolder transform)
        if task_type == "text2music":
            resolved_cover_strength = 0.72 if lm_audio_codes else 1.0
        elif task_type == "complete":
            resolved_cover_strength = 1.0
        else:
            resolved_cover_strength = round(
                max(0.25, min(0.95, 1.15 - 0.85 * float(remix_strength))),
                3,
            )

        effective_cover_source = source_wav_path
        if (
            has_source_audio
            and task_type in ("cover", "cover-nofsq", "complete")
            and source_wav_path.is_file()
        ):
            orig_cover_dur = float(sf.info(str(source_wav_path)).duration or 0.0)
            sliced_path, sliced_dur, slice_start = _slice_cover_source_window(
                source_wav_path,
                staged_root / "cover_source_window.wav",
                float(duration_sec),
            )
            if sliced_path != source_wav_path:
                effective_cover_source = sliced_path
                _log_progress(
                    "model_cache",
                    f"Sliced {orig_cover_dur:.1f}s {task_type} source to peak-energy "
                    f"{sliced_dur:.1f}s window (start={slice_start:.1f}s) for L4 VRAM safety.",
                )

        resolved_shift = 1.0 if is_sft_cfg_model else 3.0
        resolved_cover_noise = (
            round(min(0.22, max(0.08, 0.35 * float(remix_strength))), 3)
            if task_type == "cover-nofsq"
            else 0.0
        )
        # Wave 43 Root-Cause Fix: Upstream ACE-Step 1.5 uses `dcw_scaler` / `dcw_high_scaler`
        # with `dcw_wavelet="haar"`, and disables DCW on SFT/Base (active on Turbo only).
        dcw_scaler_val = 0.02 if lm_audio_codes else 0.05
        dcw_high_scaler_val = 0.06 if lm_audio_codes else 0.02
        enable_dcw = not is_sft_cfg_model
        raw_gen_params: dict[str, Any] = {
            "task_type": task_type,
            "caption": dit_caption,
            "negative_prompt": negative_prompt or None,
            "lm_negative_prompt": negative_prompt or None,
            # CRITICAL: `use_adg=False` executes stable APG (`apg_forward`); `use_adg=True`
            # triggers experimental `adg_forward` with 1/sigma blowup near t=0!
            "use_adg": guidance_method == "adg",
            "guidance_method": guidance_method,
            "lyrics": resolved_lyrics,
            "instrumental": False if task_type == "complete" else is_inst,
            "duration": float(duration_sec),
            "inference_steps": inference_steps,
            "shift": resolved_shift,
            "cfg_interval_start": 0.15 if (is_sft_cfg_model or is_jukebox_overlay) else 0.0,
            "cfg_interval_end": (
                0.92
                if use_heun_ode
                else (0.95 if (is_sft_cfg_model or is_jukebox_overlay) else 1.0)
            ),
            "dcw_enabled": enable_dcw,
            "dcw_mode": "double",
            "dcw_wavelet": "haar",
            "dcw_scaler": dcw_scaler_val,
            "dcw_high_scaler": dcw_high_scaler_val,
            "velocity_norm_threshold": 2.0,
            "enable_normalization": False,
            "cover_noise_strength": resolved_cover_noise,
            "src_audio": str(effective_cover_source) if has_source_audio else None,
            "audio_cover_strength": resolved_cover_strength,
            "repainting_start": float(retake_at_sec) if retake_at_sec is not None else 0.0,
            "repainting_end": float(repaint_end_sec) if repaint_end_sec is not None else -1.0,
            "thinking": False,
            "use_cot_metas": False,
            "use_cot_caption": False,
            "use_cot_language": False,
            "timesignature": "4",
            # CRITICAL: ALWAYS use ODE! Upstream SDE mixes shifted t_curr with unshifted next_t.
            "infer_method": "ode",
        }
        if use_heun_ode:
            raw_gen_params.update(
                {
                    "sampler_mode": "heun",
                    "velocity_ema_factor": 0.08,
                }
            )
        if task_type == "complete":
            complete_instruction = str(
                cond.get("complete_instruction")
                or "Complete the input track with DRUMS | BASS | SYNTH | PERCUSSION:"
            ).strip()
            raw_gen_params.update(
                {
                    "instruction": complete_instruction,
                    "chunk_mask_mode": "auto",
                }
            )
        elif task_type == "repaint":
            raw_gen_params.update(
                {
                    "chunk_mask_mode": "explicit",
                    "repaint_mode": "balanced",
                    "repaint_strength": 0.45,
                }
            )
        if lm_audio_codes and task_type != "complete":
            raw_gen_params["audio_codes"] = lm_audio_codes

        # Wave 40: Seed-locked micro-variation (slerp latent blending on same groove/vocal pocket).
        raw_retake_variance = cond.get("retake_variance")
        locked_seed_val: int | None = None
        for seed_key in ("seed", "retake_seed"):
            if cond.get(seed_key) is not None and str(cond.get(seed_key)).strip() != "":
                with contextlib.suppress(TypeError, ValueError):
                    parsed_seed = int(cond[seed_key])
                    if parsed_seed >= 0:
                        locked_seed_val = parsed_seed
                        break
        if raw_retake_variance is not None and str(raw_retake_variance).strip() != "":
            with contextlib.suppress(TypeError, ValueError):
                parsed_var = max(0.0, min(1.0, float(raw_retake_variance)))
                if parsed_var > 0.0:
                    raw_gen_params["retake_variance"] = round(parsed_var, 3)
        if locked_seed_val is not None:
            raw_gen_params["seed"] = locked_seed_val

        if is_sft_cfg_model:
            if use_heun_ode:
                default_sft_cfg = 5.2 if lora_active_ok else 5.8
            else:
                default_sft_cfg = 5.8 if lora_active_ok else 6.8
            try:
                raw_cfg = float(cond.get("guidance_scale") or default_sft_cfg)
            except (TypeError, ValueError):
                raw_cfg = default_sft_cfg
            raw_gen_params["guidance_scale"] = max(3.5, min(8.5, raw_cfg))
        elif is_jukebox_overlay:
            try:
                raw_cfg = float(cond.get("guidance_scale") or 4.8)
            except (TypeError, ValueError):
                raw_cfg = 4.8
            raw_gen_params["guidance_scale"] = max(3.5, min(7.0, raw_cfg))

        if bpm_int is not None:
            raw_gen_params["bpm"] = bpm_int
        if keyscale:
            raw_gen_params["keyscale"] = keyscale

        if (
            reference_wav_path is not None
            and reference_wav_path.is_file()
            and reference_wav_path.stat().st_size > 0
        ):
            raw_gen_params["reference_audio"] = str(reference_wav_path)

        def _clear_cuda_cache_best_effort() -> None:
            gc.collect()
            with contextlib.suppress(Exception):
                torch_mod_c: Any = importlib.import_module("torch")
                if bool(torch_mod_c.cuda.is_available()):
                    torch_mod_c.cuda.empty_cache()

        def _run_single_batch(
            params_dict: dict[str, Any],
            batch_sz: int,
            out_subdir: Path,
        ) -> tuple[list[Any], str | None]:
            gen_params = params_cls(**_filter_supported_kwargs(params_cls, params_dict))
            cfg_kwargs: dict[str, Any] = {
                "batch_size": max(1, int(batch_sz)),
                "audio_format": "wav32",
                "use_random_seed": locked_seed_val is None,
            }
            if locked_seed_val is not None:
                cfg_kwargs["seeds"] = [locked_seed_val + i for i in range(max(1, int(batch_sz)))]
            gen_config = config_cls(**_filter_supported_kwargs(config_cls, cfg_kwargs))
            out_subdir.mkdir(parents=True, exist_ok=True)
            result = generate_fn(handler, None, gen_params, gen_config, save_dir=str(out_subdir))
            if not getattr(result, "success", False):
                err_msg = str(
                    getattr(result, "error", None)
                    or getattr(result, "status_message", None)
                    or "generation_failed"
                )
                return [], err_msg
            return list(getattr(result, "audios", None) or []), None

        def _run_sequential_candidates(
            attempt_params: dict[str, Any],
            out_dir: Path,
            cand_dir: Path,
        ) -> tuple[list[Path], str | None]:
            candidate_wavs: list[Path] = []
            last_err: str | None = None
            for cand_idx in range(num_candidates):
                if cand_idx >= 1 and max_handler_wall_sec > 0.0:
                    elapsed_handler = time.monotonic() - handler_t0
                    avg_per_cand = elapsed_handler / max(1, len(candidate_wavs))
                    predicted_next_overrun = (
                        len(candidate_wavs) >= 1
                        and (elapsed_handler + avg_per_cand) > max_handler_wall_sec * 1.25
                    )
                    if (
                        (
                            len(candidate_wavs) >= 2
                            and elapsed_handler >= max_handler_wall_sec * 0.72
                        )
                        or (len(candidate_wavs) >= 1 and elapsed_handler >= max_handler_wall_sec)
                        or predicted_next_overrun
                    ):
                        _log_progress(
                            "synthesis",
                            f"Stopping ACE-Step sequential loop after {len(candidate_wavs)} "
                            f"candidate(s) ({elapsed_handler:.1f}s elapsed, avg "
                            f"{avg_per_cand:.1f}s/cand vs {max_handler_wall_sec:.0f}s wall budget) "
                            "so GPU ranking & upload finish cleanly inside timeout.",
                        )
                        break
                cand_params = dict(attempt_params)
                raw_codes = cand_params.get("audio_codes")
                if isinstance(raw_codes, list):
                    if cand_idx < len(raw_codes):
                        cand_params["audio_codes"] = raw_codes[cand_idx]
                    else:
                        cand_params.pop("audio_codes", None)
                audios, err_msg = _run_single_batch(cand_params, 1, out_dir / f"seq_{cand_idx}")
                _clear_cuda_cache_best_effort()
                if err_msg is not None:
                    last_err = err_msg
                    if candidate_wavs:
                        _log_progress(
                            "synthesis",
                            f"Sequential candidate {cand_idx + 1}/{num_candidates} failed "
                            f"({err_msg[:120]}); continuing with {len(candidate_wavs)} valid "
                            "candidate(s).",
                        )
                        break
                    return [], err_msg
                for sub_idx, audio_item in enumerate(audios):
                    cand_path = cand_dir / f"cand_{cand_idx}_{sub_idx}.wav"
                    if _extract_audio_entry_to_wav(audio_item, cand_path):
                        candidate_wavs.append(cand_path)
            return candidate_wavs, last_err

        def _execute_and_select(
            attempt_params: dict[str, Any],
            attempt_tag: str,
        ) -> tuple[bool, str | None]:
            out_dir = staged_root / f"outputs_{attempt_tag}"
            cand_dir = staged_root / f"candidates_{attempt_tag}"
            cand_dir.mkdir(parents=True, exist_ok=True)
            use_sequential_vram_safe = num_candidates > 1 and (
                float(duration_sec) >= 90.0 or is_sft_cfg_model or is_jukebox_overlay
            )

            candidate_wavs: list[Path] = []
            if use_sequential_vram_safe:
                candidate_wavs, seq_err = _run_sequential_candidates(
                    attempt_params, out_dir, cand_dir
                )
                if not candidate_wavs:
                    return (
                        False,
                        f"acestep_v15_generate_failed:{(seq_err or 'generation_failed')[:200]}",
                    )
            else:
                audios, err_msg = _run_single_batch(attempt_params, num_candidates, out_dir)
                if err_msg is not None:
                    is_vram_oom = any(
                        tok in err_msg.lower()
                        for tok in ("insufficient free vram", "out of memory", "cuda oom")
                    )
                    if num_candidates > 1 and is_vram_oom:
                        _log_progress(
                            "synthesis",
                            f"Batched generation hit VRAM pressure ({err_msg[:120]}); retrying "
                            f"{num_candidates} candidates sequentially with batch_size=1.",
                        )
                        _clear_cuda_cache_best_effort()
                        candidate_wavs, seq_err = _run_sequential_candidates(
                            attempt_params, out_dir, cand_dir
                        )
                        if not candidate_wavs:
                            return (
                                False,
                                f"acestep_v15_generate_failed:{(seq_err or err_msg)[:200]}",
                            )
                    else:
                        return False, f"acestep_v15_generate_failed:{err_msg[:200]}"
                else:
                    for idx, audio_item in enumerate(audios):
                        cand_path = cand_dir / f"cand_{idx}.wav"
                        if _extract_audio_entry_to_wav(audio_item, cand_path):
                            candidate_wavs.append(cand_path)

            if len(candidate_wavs) > 1:
                target_genre = str(cond.get("target_genre") or "uk_garage")
                target_bpm_val: float | None = None
                if raw_bpm is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        target_bpm_val = float(raw_bpm)
                taste_prof = (
                    cond.get("taste_profile")
                    if isinstance(cond.get("taste_profile"), Mapping)
                    else None
                )
                crate_dna_cfg = (
                    cond.get("crate_dna") if isinstance(cond.get("crate_dna"), Mapping) else None
                )
                neural_scores = _score_candidates_via_modal_clap2_batch(
                    candidate_wavs,
                    text_prompt=dit_caption,
                    conditioning=cond,
                    cache_dir=cache_dir,
                    volume=volume,
                )
                best_idx, best_path, rank_report = rank_synthesis_candidates(
                    candidate_wavs,
                    source_wav_path=effective_cover_source if has_source_audio else None,
                    target_genre=target_genre,
                    target_bpm=target_bpm_val,
                    remix_strength=float(remix_strength),
                    taste_profile=taste_prof,
                    crate_dna=crate_dna_cfg,
                    text_prompt=dit_caption,
                    cache_dir=cache_dir,
                    neural_candidate_scores=neural_scores,
                )
                output_wav_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_path, output_wav_path)
                if ranking_out is not None:
                    ranking_out.clear()
                    ranking_out.update(rank_report)
                    if lora_telemetry:
                        ranking_out.update(lora_telemetry)
                _log_progress(
                    "synthesis",
                    f"Best-of-{len(candidate_wavs)} ({rank_report.get('ranking_mode')}) "
                    f"selected candidate #{best_idx + 1} "
                    f"(score={rank_report['selected_score']:.2f}/10).",
                )
            elif len(candidate_wavs) == 1:
                output_wav_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate_wavs[0], output_wav_path)
                if ranking_out is not None and lora_telemetry:
                    ranking_out.update(lora_telemetry)
            else:
                return False, "acestep_v15_empty_audio_output"
            return True, None

        gen_ok, gen_err = _execute_and_select(raw_gen_params, "pass1")
        if not gen_ok:
            return (
                False,
                gen_err or "acestep_v15_generate_failed",
                "dsp_club_conditioning_warmup_fallback",
                checkpoint_id,
            )

        if output_wav_path.is_file() and output_wav_path.stat().st_size > 0:
            winner_integrity = audit_audio_integrity(output_wav_path)
            if not winner_integrity.passed:
                _log_progress(
                    "synthesis",
                    f"Post-generation integrity check FAILED "
                    f"({','.join(winner_integrity.failure_reasons)}); executing one conservative "
                    "ODE+APG retry.",
                )
                retry_params = dict(raw_gen_params)
                retry_params["use_adg"] = False
                retry_params["infer_method"] = "ode"
                retry_params["shift"] = 1.0 if is_sft_cfg_model else 3.0
                if is_sft_cfg_model or is_jukebox_overlay:
                    retry_params["guidance_scale"] = 5.0
                if task_type == "text2music":
                    retry_params.pop("audio_codes", None)
                    retry_params["audio_cover_strength"] = 1.0
                retry_ok, retry_err = _execute_and_select(retry_params, "retry_safe")
                if not retry_ok:
                    with contextlib.suppress(OSError):
                        output_wav_path.unlink(missing_ok=True)
                    return (
                        False,
                        retry_err
                        or f"audio_integrity_failed:{','.join(winner_integrity.failure_reasons)}",
                        "dsp_club_conditioning_warmup_fallback",
                        checkpoint_id,
                    )
                winner_integrity = audit_audio_integrity(output_wav_path)
                if not winner_integrity.passed:
                    with contextlib.suppress(OSError):
                        output_wav_path.unlink(missing_ok=True)
                    return (
                        False,
                        f"audio_integrity_failed:{','.join(winner_integrity.failure_reasons)}",
                        "dsp_club_conditioning_warmup_fallback",
                        checkpoint_id,
                    )

            if effective_engine == "humaneness_jukebox_12":
                mode_label = "humaneness_jukebox_12_gpu"
                out_ckpt = MODAL_HUMANENESS_JUKEBOX_12_REPO
            elif effective_engine == "ace_step_15_xl_base":
                mode_label = "ace_step_15_xl_base_gpu"
                out_ckpt = MODAL_ACE_STEP_XL_BASE_REPO
            elif effective_engine == "ace_step_15_xl_sft":
                mode_label = (
                    "ace_step_15_xl_sft_a2a_routed"
                    if routed_flash_to_xl_turbo
                    else "ace_step_15_xl_sft_gpu"
                )
                out_ckpt = MODAL_ACE_STEP_XL_SFT_REPO
            elif routed_flash_to_xl_turbo:
                mode_label = "ace_step_15_xl_turbo_a2a_routed"
                out_ckpt = checkpoint_id
            else:
                mode_label = "ace_step_15_xl_turbo_gpu"
                out_ckpt = checkpoint_id
            return True, None, mode_label, out_ckpt

        return (
            False,
            "acestep_v15_empty_audio_output",
            "dsp_club_conditioning_warmup_fallback",
            checkpoint_id,
        )
    except Exception as exc:
        _log_progress(
            "model_cache",
            f"ACE-Step 1.5 AceStepHandler failed ({type(exc).__name__}: {exc}).",
        )
        return (
            False,
            f"acestep_v15_runtime_error:{type(exc).__name__}:{str(exc)[:180]}",
            "dsp_club_conditioning_warmup_fallback",
            checkpoint_id,
        )
    finally:
        shutil.rmtree(staged_root, ignore_errors=True)


def _try_run_ace_step_15_xl_gpu(
    request: SynthesisRequest,
    *,
    source_wav_path: Path,
    output_wav_path: Path,
    conditioning: Mapping[str, Any],
    cache_dir: Path,
    resolved_engine: str | None = None,
    retake_at_sec: float | None = None,
    remix_strength: float = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float = 0.75,
    reference_wav_path: Path | None = None,
    ranking_out: dict[str, Any] | None = None,
    volume: Any = None,
) -> tuple[bool, str | None, str, str]:
    """Run real ACE-Step 1.5 XL (Turbo/SFT/Base) / Flash / Jukebox 1.2 GPU inference."""
    active_engine = resolved_engine or request.engine
    if not (
        active_engine.startswith("ace_step_15")
        or active_engine in ("ace_music_v1_flash", "magenta_rt3_layer", "humaneness_jukebox_12")
    ):
        _log_progress(
            "model_cache",
            f"Engine '{active_engine}' does not have a Modal neural synth checkpoint.",
        )
        return False, "unsupported_neural_engine", "dsp_club_conditioning_warmup_fallback", ""

    has_source_audio = source_wav_path.is_file() and source_wav_path.stat().st_size > 0
    has_abc_score = bool(str(conditioning.get("abc_score") or "").strip())
    routed_flash_to_xl_turbo = (
        active_engine == "ace_music_v1_flash"
        and has_source_audio
        and not has_abc_score
        and retake_at_sec is None
    )

    if routed_flash_to_xl_turbo:
        xl_sft_dir = _resolve_engine_cache_dir("ace_step_15_xl_sft", cache_dir)
        if xl_sft_dir.is_dir() and any(xl_sft_dir.iterdir()):
            effective_engine = "ace_step_15_xl_sft"
        else:
            effective_engine = "ace_step_15_xl"
    else:
        effective_engine = active_engine
    model_dir = _resolve_engine_cache_dir(effective_engine, cache_dir)
    if effective_engine == "ace_music_v1_flash":
        checkpoint_id = MODAL_ACE_MUSIC_FLASH_REPO
    elif effective_engine == "humaneness_jukebox_12":
        checkpoint_id = MODAL_HUMANENESS_JUKEBOX_12_REPO
    elif effective_engine == "ace_step_15_xl_base":
        checkpoint_id = MODAL_ACE_STEP_XL_BASE_REPO
    elif effective_engine == "ace_step_15_xl_sft":
        checkpoint_id = MODAL_ACE_STEP_XL_SFT_REPO
    elif effective_engine == "magenta_rt3_layer":
        checkpoint_id = MODAL_MRT3_REPO
    else:
        checkpoint_id = MODAL_ACE_STEP_XL_TURBO_REPO

    if not model_dir.is_dir() or not any(model_dir.iterdir()):
        _log_progress(
            "model_cache",
            f"Missing cached neural weights at '{model_dir}' for checkpoint '{checkpoint_id}'. "
            "Run Warmup Modal Model Weights (.github/workflows/warmup_modal_weights.yml).",
        )
        return (
            False,
            f"weights_not_cached:{model_dir}",
            (
                "dsp_ace_music_v1_flash_fallback"
                if active_engine == "ace_music_v1_flash"
                else "dsp_club_conditioning_warmup_fallback"
            ),
            checkpoint_id,
        )

    try:
        torch_mod: Any = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            _log_progress("model_cache", "CUDA unavailable; cannot execute GPU neural inference.")
            return False, "cuda_unavailable", "dsp_club_conditioning_warmup_fallback", checkpoint_id
    except Exception:
        _log_progress("model_cache", "PyTorch unavailable; cannot execute GPU neural inference.")
        return False, "torch_unavailable", "dsp_club_conditioning_warmup_fallback", checkpoint_id

    prompt = str(conditioning.get("text_prompt") or "UK garage club remix 132 BPM")
    lora_path = _resolve_lora_adapter_path(lora_adapter_name, cache_dir)
    if lora_adapter_name.strip() and lora_path is None:
        _log_progress(
            "model_cache",
            f"Requested LoRA '{lora_adapter_name}' not found under '{cache_dir / 'loras'}'; "
            "continuing with base checkpoint.",
        )

    resolved_retake_sec, resolved_retake_end_sec = _normalize_retake_window(
        retake_at_sec,
        conditioning.get("retake_end_sec"),
    )

    # 1. ACE Music V1 Flash CLI path (retake/replace or prompt/ABC generation)
    acemusic_bin = shutil.which("acemusic")
    if effective_engine == "ace_music_v1_flash" and acemusic_bin:
        flash_outcome = _run_acemusic_flash_cli(
            acemusic_bin=acemusic_bin,
            model_dir=model_dir,
            source_wav_path=source_wav_path,
            output_wav_path=output_wav_path,
            prompt=prompt,
            duration_sec=float(request.duration_sec),
            checkpoint_id=checkpoint_id,
            conditioning=conditioning,
            retake_at_sec=resolved_retake_sec,
            retake_end_sec=resolved_retake_end_sec,
            lora_path=lora_path,
            lora_scale=lora_scale,
            reference_wav_path=reference_wav_path,
            ranking_out=ranking_out,
            cache_dir=cache_dir,
            volume=volume,
        )
        if not flash_outcome[0] and resolved_retake_sec is not None and has_source_audio:
            xl_sft_fb_dir = _resolve_engine_cache_dir("ace_step_15_xl_sft", cache_dir)
            xl_turbo_fb_dir = _resolve_engine_cache_dir("ace_step_15_xl", cache_dir)
            fb_engine = ""
            fb_dir: Path | None = None
            fb_ckpt = ""
            if xl_sft_fb_dir.is_dir() and any(xl_sft_fb_dir.iterdir()):
                fb_engine = "ace_step_15_xl_sft"
                fb_dir = xl_sft_fb_dir
                fb_ckpt = MODAL_ACE_STEP_XL_SFT_REPO
            elif xl_turbo_fb_dir.is_dir() and any(xl_turbo_fb_dir.iterdir()):
                fb_engine = "ace_step_15_xl"
                fb_dir = xl_turbo_fb_dir
                fb_ckpt = MODAL_ACE_STEP_XL_TURBO_REPO
            if fb_dir is not None:
                _log_progress(
                    "synthesis",
                    f"ACE-Music Flash surgical repair unavailable ({flash_outcome[1]}); "
                    f"falling back to commercial-safe MIT '{fb_engine}' repaint "
                    f"[{resolved_retake_sec:g}s..{resolved_retake_end_sec or 'end'}].",
                )
                repaint_outcome = _run_acestep_v15_handler(
                    model_dir=fb_dir,
                    cache_dir=cache_dir,
                    source_wav_path=source_wav_path,
                    output_wav_path=output_wav_path,
                    prompt=prompt,
                    duration_sec=float(request.duration_sec),
                    checkpoint_id=fb_ckpt,
                    routed_flash_to_xl_turbo=True,
                    has_source_audio=True,
                    retake_at_sec=resolved_retake_sec,
                    repaint_end_sec=resolved_retake_end_sec,
                    remix_strength=remix_strength,
                    lora_path=lora_path,
                    lora_scale=lora_scale,
                    conditioning=conditioning,
                    reference_wav_path=reference_wav_path,
                    ranking_out=ranking_out,
                    effective_engine=fb_engine,
                    volume=volume,
                )
                if repaint_outcome is not None and repaint_outcome[0]:
                    return repaint_outcome
        return flash_outcome

    # 2. Official ACE-Step 1.5 handler (`acestep.handler.AceStepHandler` + `generate_music`)
    if effective_engine.startswith("ace_step_15") or effective_engine == "humaneness_jukebox_12":
        v15_outcome = _run_acestep_v15_handler(
            model_dir=model_dir,
            cache_dir=cache_dir,
            source_wav_path=source_wav_path,
            output_wav_path=output_wav_path,
            prompt=prompt,
            duration_sec=float(request.duration_sec),
            checkpoint_id=checkpoint_id,
            routed_flash_to_xl_turbo=routed_flash_to_xl_turbo,
            has_source_audio=has_source_audio,
            retake_at_sec=resolved_retake_sec,
            repaint_end_sec=resolved_retake_end_sec,
            remix_strength=remix_strength,
            lora_path=lora_path,
            lora_scale=lora_scale,
            conditioning=conditioning,
            reference_wav_path=reference_wav_path,
            ranking_out=ranking_out,
            effective_engine=effective_engine,
            volume=volume,
        )
        if v15_outcome is not None:
            return v15_outcome

    # 3. Legacy `acestep.pipeline_ace_step` runtime if installed
    try:
        acestep_mod: Any = importlib.import_module("acestep.pipeline_ace_step")
        pipeline_cls: Any = getattr(acestep_mod, "ACEStepPipeline", None)
        if pipeline_cls is not None:
            _log_progress(
                "model_cache",
                f"Loading ACEStepPipeline for '{checkpoint_id}' from '{model_dir}' "
                f"(remix_strength={remix_strength:g}, "
                f"lora={lora_path.name if lora_path else 'none'}).",
            )
            pipeline = pipeline_cls(checkpoint_dir=str(model_dir), dtype="bfloat16")
            call_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "audio_duration": float(request.duration_sec),
                "src_audio_path": str(source_wav_path),
                "ref_audio_strength": float(remix_strength),
                "save_path": str(output_wav_path),
            }
            if lora_path is not None:
                call_kwargs["lora_name_or_path"] = str(lora_path)
                call_kwargs["lora_weight"] = float(lora_scale)
            pipeline(**call_kwargs)
            if output_wav_path.is_file() and output_wav_path.stat().st_size > 0:
                mode_label = (
                    "ace_step_15_xl_turbo_a2a_routed"
                    if routed_flash_to_xl_turbo
                    else "ace_step_15_xl_turbo_gpu"
                )
                return True, None, mode_label, checkpoint_id
            return (
                False,
                "empty_neural_output",
                "dsp_club_conditioning_warmup_fallback",
                checkpoint_id,
            )
    except ImportError:
        pass
    except Exception as exc:
        _log_progress(
            "model_cache",
            f"ACEStepPipeline failed ({type(exc).__name__}); trying transformers pipeline.",
        )

    # 3. Hugging Face `transformers` text-to-audio pipeline with trust_remote_code=True
    try:
        transformers_mod: Any = importlib.import_module("transformers")
        hf_pipeline_fn: Any = getattr(transformers_mod, "pipeline", None)
        if hf_pipeline_fn is None:
            return (
                False,
                "transformers_pipeline_missing",
                "dsp_club_conditioning_warmup_fallback",
                checkpoint_id,
            )

        _log_progress(
            "model_cache",
            f"Loading transformers text-to-audio pipeline from '{model_dir}' "
            f"(checkpoint={checkpoint_id}, remix_strength={remix_strength:g}).",
        )
        pipe = hf_pipeline_fn(
            "text-to-audio",
            model=str(model_dir),
            trust_remote_code=True,
            device=0,
            torch_dtype=torch_mod.bfloat16,
        )
        if lora_path is not None:
            model_obj = getattr(pipe, "model", None)
            if model_obj is not None:
                load_lora = getattr(model_obj, "load_adapter", None)
                if callable(load_lora):
                    load_lora(str(lora_path), adapter_name="custom_lora")
                    set_adapters = getattr(model_obj, "set_adapters", None)
                    if callable(set_adapters):
                        set_adapters(["custom_lora"], adapter_weights=[float(lora_scale)])
                else:
                    peft_mod: Any = importlib.import_module("peft")
                    peft_cls: Any = getattr(peft_mod, "PeftModel", None)
                    if peft_cls is not None and lora_path.is_dir():
                        pipe.model = peft_cls.from_pretrained(model_obj, str(lora_path))

        forward_params: dict[str, Any] = {
            "num_inference_steps": 8,
            "audio_length_in_s": float(request.duration_sec),
        }
        if has_source_audio:
            src_audio, src_sr = sf.read(str(source_wav_path), dtype="float32", always_2d=True)
            forward_params["source_audio"] = src_audio
            forward_params["source_sample_rate"] = int(src_sr)
            forward_params["strength"] = float(remix_strength)

        raw_out = pipe(prompt, forward_params=forward_params)
        if _write_pipeline_audio_to_wav(raw_out, output_wav_path):
            mode_label = (
                "ace_step_15_xl_turbo_a2a_routed"
                if routed_flash_to_xl_turbo
                else (
                    "ace_music_v1_flash_gpu"
                    if effective_engine == "ace_music_v1_flash"
                    else "ace_step_15_xl_turbo_gpu"
                )
            )
            return True, None, mode_label, checkpoint_id
        return False, "empty_neural_output", "dsp_club_conditioning_warmup_fallback", checkpoint_id
    except Exception as exc:
        _log_progress(
            "model_cache",
            f"Neural inference failed ({type(exc).__name__}: {exc}).",
        )
        return (
            False,
            f"neural_error:{type(exc).__name__}",
            "dsp_club_conditioning_warmup_fallback",
            checkpoint_id,
        )


def _run_neural_engine_with_budget(
    *,
    budget_sec: float,
    runner_fn: Callable[[], tuple[Any, ...]],
) -> tuple[bool, str | None, str | None, str]:
    """Bound neural weight loading / inference so cold fetches never stall Modal past budget."""
    bounded = max(0.01, float(budget_sec))
    done_event = threading.Event()
    outcome: list[tuple[bool, str | None, str | None, str]] = []

    def _target() -> None:
        try:
            raw = runner_fn()
            if len(raw) >= 4:
                outcome.append((bool(raw[0]), raw[1], raw[2], str(raw[3] or "")))
            elif len(raw) == 2:
                outcome.append((bool(raw[0]), raw[1], None, ""))
            else:
                outcome.append((False, "neural_invalid_outcome", None, ""))
        except Exception as exc:
            outcome.append((False, f"neural_error:{type(exc).__name__}", None, ""))
        finally:
            done_event.set()

    worker = threading.Thread(target=_target, name="modal-neural-init-guard", daemon=True)
    worker.start()
    if not done_event.wait(timeout=bounded):
        _log_progress(
            "model_cache",
            f"Neural weight init/inference exceeded {bounded:g}s budget.",
        )
        return False, f"cold_init_budget_exceeded_{bounded:g}s", None, ""
    return outcome[0] if outcome else (False, "neural_no_outcome", None, "")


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
    strict_neural: bool = True,
    remix_strength: float = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float = 0.75,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    volume: Any = None,
    weight_init_budget_sec: float = MODAL_COLD_WEIGHT_INIT_BUDGET_SEC,
    neural_runner: Callable[[], tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Download source from B2, run real neural synthesis (or explicit fallback), upload to B2."""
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
    resolved_remix_strength = _normalize_remix_strength(
        remix_strength if remix_strength is not None else cond_dict.get("remix_strength"),
        default=float(validated_req.cover_strength),
    )
    resolved_lora_name = (
        lora_adapter_name or str(cond_dict.get("lora_adapter_name") or "")
    ).strip()
    resolved_lora_scale = _normalize_lora_scale(
        lora_scale if lora_scale is not None else cond_dict.get("lora_scale"),
        default=0.75,
    )
    effective_req = validated_req.model_copy(update={"cover_strength": resolved_remix_strength})

    gpu_type, compute_tier = _detect_gpu_runtime()
    _log_progress(
        "start",
        f"engine={resolved_engine} stage={effective_req.stage} gpu={gpu_type} "
        f"tier={compute_tier} duration_sec={effective_req.duration_sec} "
        f"strict_neural={strict_neural} remix_strength={resolved_remix_strength:g} "
        f"lora={resolved_lora_name or 'none'} retake_at_sec={resolved_retake_sec} "
        f"init_budget_sec={weight_init_budget_sec:g}",
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-modal-"))
    try:
        cleaned_source_key = (b2_source_key or "").strip()
        decoded_wav = tmp_dir / "source_48k.wav"
        if cleaned_source_key:
            source_name = Path(cleaned_source_key).name or "source.wav"
            local_source = tmp_dir / source_name

            dl_start = time.monotonic()
            _log_progress("b2_download", f"Downloading '{cleaned_source_key}' from B2 staging.")
            b2_client.download_file(cleaned_source_key, local_source)
            dl_bytes = local_source.stat().st_size if local_source.is_file() else 0
            _log_progress(
                "b2_download",
                f"Downloaded {dl_bytes} bytes in {time.monotonic() - dl_start:.2f}s.",
            )

            decode_start = time.monotonic()
            stereo, sample_rate = _decode_source_to_48k_stereo(local_source, decoded_wav)
            if not decoded_wav.is_file():
                sf.write(str(decoded_wav), stereo, sample_rate, subtype="PCM_24", format="WAV")
            _log_progress(
                "decode",
                f"Decoded {stereo.shape[0]} samples @ {sample_rate}Hz in "
                f"{time.monotonic() - decode_start:.2f}s.",
            )
        else:
            # Pure text-to-music (Create Original): keep decoded_wav absent so neural engines
            # enter task_type="text2music" cleanly without any Drive/B2 input track.
            decoded_wav = tmp_dir / "no_source_audio.wav"
            sample_rate = 48000
            seed_dur = max(4.0, min(30.0, float(effective_req.duration_sec)))
            t_arr = np.linspace(0.0, seed_dur, int(sample_rate * seed_dur), endpoint=False)
            seed_wave = 0.25 * np.sin(2.0 * np.pi * 55.0 * t_arr) + 0.12 * np.sin(
                2.0 * np.pi * 220.0 * t_arr
            )
            stereo = np.column_stack([seed_wave, seed_wave]).astype(np.float64)
            _log_progress(
                "b2_download",
                "Zero-input text-to-music mode active (b2_source_key empty; skipped B2 download).",
            )

        reference_wav_path: Path | None = None
        b2_ref_key = str(cond_dict.get("b2_reference_audio_key") or "").strip()
        if b2_ref_key:
            try:
                local_ref_raw = tmp_dir / f"ref_timbre_{Path(b2_ref_key).name or 'ref.wav'}"
                b2_client.download_file(b2_ref_key, local_ref_raw)
                decoded_ref = tmp_dir / "ref_timbre_48k.wav"
                ref_stereo, ref_sr = _decode_source_to_48k_stereo(local_ref_raw, decoded_ref)
                if not decoded_ref.is_file():
                    sf.write(str(decoded_ref), ref_stereo, ref_sr, subtype="PCM_24", format="WAV")
                if decoded_ref.is_file() and decoded_ref.stat().st_size > 0:
                    reference_wav_path = decoded_ref
                    _log_progress(
                        "b2_download",
                        f"Prepared Sound Cluster reference_audio timbre '{b2_ref_key}'.",
                    )
            except Exception as ref_exc:
                _log_progress(
                    "b2_download",
                    f"Optional reference_audio download skipped ({type(ref_exc).__name__}).",
                )

        cache_before = _snapshot_cache_state(resolved_cache_dir)
        _log_progress(
            "model_cache",
            f"Checking model cache mount '{resolved_cache_dir}' for engine='{resolved_engine}' "
            f"(files={cache_before[0]}, bytes={cache_before[1]}).",
        )

        synth_start = time.monotonic()
        output_wav = tmp_dir / "synthesized_remix.wav"
        candidate_ranking: dict[str, Any] = {}

        def _default_neural_call() -> tuple[bool, str | None, str, str]:
            return _try_run_ace_step_15_xl_gpu(
                effective_req,
                source_wav_path=decoded_wav,
                output_wav_path=output_wav,
                conditioning=cond_dict,
                cache_dir=resolved_cache_dir,
                resolved_engine=resolved_engine,
                retake_at_sec=resolved_retake_sec,
                remix_strength=resolved_remix_strength,
                lora_adapter_name=resolved_lora_name,
                lora_scale=resolved_lora_scale,
                reference_wav_path=reference_wav_path,
                ranking_out=candidate_ranking,
                volume=volume,
            )

        used_neural, fallback_reason, neural_mode_hint, checkpoint_id = (
            _run_neural_engine_with_budget(
                budget_sec=weight_init_budget_sec,
                runner_fn=neural_runner if neural_runner is not None else _default_neural_call,
            )
        )

        cache_after = _snapshot_cache_state(resolved_cache_dir)
        volume_committed = _commit_volume_if_updated(volume, cache_before, cache_after)

        is_fallback = False
        if used_neural and output_wav.is_file() and output_wav.stat().st_size > 0:
            model_mode = neural_mode_hint or (
                "ace_music_v1_flash_gpu"
                if resolved_engine == "ace_music_v1_flash"
                else "ace_step_15_xl_turbo_gpu"
            )
            out_info = sf.info(str(output_wav))
            out_sr = int(out_info.samplerate)
            duration_sec = round(float(out_info.duration), 3)
            fallback_reason = None
            resolved_checkpoint = checkpoint_id or (
                MODAL_ACE_MUSIC_FLASH_REPO
                if resolved_engine == "ace_music_v1_flash"
                else MODAL_ACE_STEP_XL_TURBO_REPO
            )
        else:
            reason = fallback_reason or "neural_inference_failed"
            expected_cache = _resolve_engine_cache_dir(
                "ace_step_15_xl"
                if resolved_engine == "ace_music_v1_flash" and resolved_retake_sec is None
                else resolved_engine,
                resolved_cache_dir,
            )
            if strict_neural:
                raise StrictNeuralExecutionError(
                    f"Strict Neural Mode blocked DSP fallback for engine='{resolved_engine}' "
                    f"(reason={reason}). Expected cached weights in '{expected_cache}'. "
                    "Run GitHub Actions workflow 'Warmup Modal Model Weights' "
                    "(.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode."
                )

            is_fallback = True
            resolved_checkpoint = ""
            fallback_reason = reason
            gpu_conditioned = _try_run_torch_gpu_club_remix_conditioning(
                stereo,
                sample_rate,
                request=effective_req,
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
                    request=effective_req,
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
            f"Completed synthesis engine={resolved_engine} mode={model_mode} "
            f"is_fallback={is_fallback} sr={out_sr}Hz "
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
                "is_fallback": str(is_fallback).lower(),
            },
        )
        ul_bytes = output_wav.stat().st_size if output_wav.is_file() else 0
        total_elapsed = round(time.monotonic() - total_start, 3)
        _log_progress(
            "b2_upload",
            f"Uploaded {ul_bytes} bytes in {time.monotonic() - ul_start:.2f}s "
            f"(total={total_elapsed:.2f}s).",
        )
        result_payload: dict[str, Any] = {
            "engine_used": resolved_engine,
            "gpu_type": gpu_type,
            "compute_tier": compute_tier,
            "duration_sec": duration_sec,
            "b2_output_key": uploaded_key,
            "model_mode": model_mode,
            "checkpoint": resolved_checkpoint,
            "is_fallback": is_fallback,
            "fallback_reason": fallback_reason,
            "remix_strength": resolved_remix_strength,
            "lora_adapter_name": resolved_lora_name or None,
            "lora_scale": resolved_lora_scale,
            "retake_at_sec": resolved_retake_sec,
            "sample_rate": out_sr,
            "cache_mount": str(resolved_cache_dir),
            "volume_committed": volume_committed,
            "elapsed_sec": total_elapsed,
            "reference_timbre_used": bool(reference_wav_path),
        }
        if candidate_ranking:
            result_payload["candidate_ranking"] = candidate_ranking
        return result_payload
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
    side_scale = (
        0.85 if separation_mode in ("dereverb_clean_inst", "stem_fission_dereverb") else 1.0
    )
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

    if separation_mode in (
        "four_stem",
        "subroformer_4stem_48k",
        "subroformer_eco_4stem_48k",
        "stem_fission_4stem",
        "stem_fission_large",
        "stem_fission_fast",
        "stem_fission_full_dereverb",
    ):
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
    """Run real BS-RoFormer + HTDemucs FT neural stem separation via `audio-separator`."""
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
            if "vocal" in lower_name and "no_vocal" not in lower_name:
                target = out_dir / "vocals.wav"
                shutil.copy2(candidate, target)
                stem_files["vocals"] = target
            elif "inst" in lower_name or "no_vocal" in lower_name:
                target = out_dir / "instrumental.wav"
                shutil.copy2(candidate, target)
                stem_files["instrumental"] = target

        if (
            separation_mode == "dereverb_clean_inst"
            and (model_dir / MODAL_ROFORMER_DEREVERB_CKPT).is_file()
        ):
            for target_key in ("vocals", "instrumental"):
                if target_key not in stem_files:
                    continue
                dereverb_out = out_dir / f"roformer_dereverb_{target_key}"
                dereverb_out.mkdir(parents=True, exist_ok=True)
                dereverb_sep = separator_cls(
                    model_file_dir=str(model_dir),
                    output_dir=str(dereverb_out),
                    output_format="WAV",
                    sample_rate=48000,
                )
                dereverb_sep.load_model(model_filename=MODAL_ROFORMER_DEREVERB_CKPT)
                dv_files = dereverb_sep.separate(str(stem_files[target_key]))
                for dv in dv_files or []:
                    dv_path = Path(str(dv))
                    if not dv_path.is_absolute():
                        dv_path = dereverb_out / dv_path
                    if dv_path.is_file() and (
                        "noreverb" in dv_path.name.lower() or "dry" in dv_path.name.lower()
                    ):
                        shutil.copy2(dv_path, stem_files[target_key])
                        break

        if "instrumental" not in stem_files or "vocals" not in stem_files:
            return None, "roformer_incomplete_outputs"

        if separation_mode == "four_stem":
            # Real neural 4-stem split via htdemucs_ft.yaml for drums, bass, and other
            demucs_out = out_dir / "htdemucs_raw"
            demucs_out.mkdir(parents=True, exist_ok=True)
            demucs_sep = separator_cls(
                model_file_dir=str(model_dir),
                output_dir=str(demucs_out),
                output_format="WAV",
                sample_rate=48000,
            )
            demucs_sep.load_model(model_filename=MODAL_HTDEMUCS_FT_CKPT)
            demucs_outputs = demucs_sep.separate(str(source_wav_path))
            for item in demucs_outputs or []:
                candidate = Path(str(item))
                if not candidate.is_absolute():
                    candidate = demucs_out / candidate
                if not candidate.is_file():
                    continue
                lower_name = candidate.name.lower()
                for stem_key in ("drums", "bass", "other"):
                    if stem_key in lower_name:
                        dest = out_dir / f"{stem_key}.wav"
                        shutil.copy2(candidate, dest)
                        stem_files[stem_key] = dest
                        break

            missing_four = [k for k in ("drums", "bass", "other") if k not in stem_files]
            if missing_four:
                return None, f"htdemucs_incomplete_outputs:{','.join(missing_four)}"

        return stem_files, None
    except Exception as exc:
        _log_progress(
            "roformer",
            f"BS-RoFormer/HTDemucs neural separation failed ({type(exc).__name__}: {exc}).",
        )
        return None, f"roformer_error:{type(exc).__name__}"


def _find_subroformer_checkpoint_and_config(sub_dir: Path) -> tuple[Path | None, Path | None]:
    """Recursively locate the preferred SubRoformer checkpoint and YAML config, skipping CoreML."""
    if not sub_dir.is_dir():
        return None, None

    ckpt_suffixes = (".safetensors", ".ckpt", ".pth", ".onnx")
    cfg_suffixes = (".yaml", ".yml")
    ckpt_candidates: list[tuple[int, str, Path]] = []
    cfg_candidates: list[tuple[int, str, Path]] = []

    for path in sub_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = [part.lower() for part in path.relative_to(sub_dir).parts]
        if "coreml" in rel_parts:
            continue

        lower_name = path.name.lower()
        suffix = path.suffix.lower()
        if suffix in ckpt_suffixes:
            in_checkpoints = "checkpoints" in rel_parts
            is_safetensors = suffix == ".safetensors"
            is_perceptual = "perceptual_finetuned" in lower_name
            is_fp16 = "_fp16" in lower_name
            if is_perceptual and is_safetensors and not is_fp16:
                priority = 0
            elif is_perceptual and is_safetensors:
                priority = 1
            elif in_checkpoints and is_safetensors and not is_fp16:
                priority = 2
            elif in_checkpoints and is_safetensors:
                priority = 3
            else:
                priority = 4
            ckpt_candidates.append((priority, "/".join(rel_parts), path))
        elif suffix in cfg_suffixes:
            in_configs = "configs" in rel_parts
            is_base_cfg = lower_name == "sbroformer_base_4stem.yaml"
            if in_configs and is_base_cfg:
                priority = 0
            elif is_base_cfg:
                priority = 1
            elif in_configs:
                priority = 2
            else:
                priority = 3
            cfg_candidates.append((priority, "/".join(rel_parts), path))

    ckpt_candidates.sort(key=lambda item: (item[0], item[1]))
    cfg_candidates.sort(key=lambda item: (item[0], item[1]))
    best_ckpt = ckpt_candidates[0][2] if ckpt_candidates else None
    best_cfg = cfg_candidates[0][2] if cfg_candidates else None
    return best_ckpt, best_cfg


def _resolve_subroformer_eco_checkpoint_and_config(
    eco_dir: Path,
    base_sub_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Locate `SubRoformer-Eco` Ramen `.safetensors` weights & base `sbroformer_base_4stem.yaml`.

    Skips `dsp.safetensors`, `experimental/` INT8, and CoreML artifacts. Resolves the YAML
    architecture config from `eco_dir` (if bundled), `base_sub_dir` (`/models_cache/subroformer`),
    or `subroformer.configs.get_config_path("sbroformer_base_4stem.yaml")`.
    """
    if not eco_dir.is_dir():
        return None, None

    ckpt_candidates: list[tuple[int, str, Path]] = []
    cfg_candidates: list[tuple[int, str, Path]] = []
    for path in eco_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = [part.lower() for part in path.relative_to(eco_dir).parts]
        if any(skip in rel_parts for skip in ("coreml", "experimental")):
            continue
        lower_name = path.name.lower()
        suffix = path.suffix.lower()
        if suffix == ".safetensors":
            if lower_name == "dsp.safetensors" or "int8" in lower_name:
                continue
            if lower_name == "subroformer_eco_final_v2.safetensors":
                priority = 0
            elif "subroformer_eco_final" in lower_name or "final_v2" in lower_name:
                priority = 1
            else:
                priority = 2
            ckpt_candidates.append((priority, "/".join(rel_parts), path))
        elif suffix in (".yaml", ".yml"):
            priority = 0 if lower_name == "sbroformer_base_4stem.yaml" else 1
            cfg_candidates.append((priority, "/".join(rel_parts), path))

    ckpt_candidates.sort(key=lambda item: (item[0], item[1]))
    cfg_candidates.sort(key=lambda item: (item[0], item[1]))
    best_ckpt = ckpt_candidates[0][2] if ckpt_candidates else None
    best_cfg = cfg_candidates[0][2] if cfg_candidates else None

    if best_cfg is None and base_sub_dir.is_dir():
        _, base_cfg = _find_subroformer_checkpoint_and_config(base_sub_dir)
        best_cfg = base_cfg

    if best_cfg is None:
        with contextlib.suppress(Exception):
            cfg_mod: Any = importlib.import_module("subroformer.configs")
            get_cfg_fn: Any = getattr(cfg_mod, "get_config_path", None)
            if callable(get_cfg_fn):
                resolved = get_cfg_fn("sbroformer_base_4stem.yaml")
                if resolved is not None:
                    best_cfg = Path(str(resolved))
    return best_ckpt, best_cfg


def _try_run_subroformer_separator(
    source_wav_path: Path,
    *,
    out_dir: Path,
    cache_dir: Path,
    eco_mode: bool = False,
) -> tuple[dict[str, Path] | None, str | None]:
    """Run single-pass 48 kHz 4-stem separation via `SubRoformer` or `SubRoformer-Eco`."""
    label = "subroformer_eco" if eco_mode else "subroformer"
    sub_dir = cache_dir / ("subroformer-eco" if eco_mode else "subroformer")
    if not sub_dir.is_dir() or not any(sub_dir.iterdir()):
        return None, f"{label}_weights_not_cached:{sub_dir}"

    if eco_mode:
        ckpt_path, cfg_path = _resolve_subroformer_eco_checkpoint_and_config(
            sub_dir,
            cache_dir / "subroformer",
        )
    else:
        ckpt_path, cfg_path = _find_subroformer_checkpoint_and_config(sub_dir)
    if ckpt_path is None:
        return None, f"{label}_checkpoint_missing:{sub_dir}"
    if eco_mode and cfg_path is None:
        return None, f"{label}_config_missing:{sub_dir}"

    try:
        engine_mod: Any = importlib.import_module("subroformer.inference.engine")
        separate_file_fn: Any = getattr(engine_mod, "separate_file", None)
        if not callable(separate_file_fn):
            return None, "subroformer_package_not_installed"
    except Exception:
        return None, "subroformer_package_not_installed"

    raw_out = out_dir / f"{label}_raw"
    # SubRoformer writes outputs with mode='x' and raises FileExistsError if any WAV already exists
    shutil.rmtree(raw_out, ignore_errors=True)

    try:
        outputs = separate_file_fn(
            str(cfg_path) if cfg_path is not None else None,
            str(ckpt_path),
            str(source_wav_path),
            str(raw_out),
            device="auto",
            precision="auto",
            hop_ratio=4,
            batch_size=1,
            local_files_only=True,
            backend="torch",
        )
        stem_files: dict[str, Path] = {}
        candidate_paths: list[Path] = []
        for item in outputs or []:
            candidate = Path(str(item))
            if not candidate.is_absolute():
                candidate = raw_out / candidate
            candidate_paths.append(candidate)
        if raw_out.is_dir():
            for wav_path in sorted(raw_out.glob("*.wav")):
                if wav_path not in candidate_paths:
                    candidate_paths.append(wav_path)

        for candidate in candidate_paths:
            if not candidate.is_file():
                continue
            lower_name = candidate.name.lower()
            for stem_key in ("vocals", "drums", "bass", "other"):
                if stem_key in lower_name and stem_key not in stem_files:
                    dest = out_dir / f"{stem_key}.wav"
                    shutil.copy2(candidate, dest)
                    stem_files[stem_key] = dest
                    break

        missing = [k for k in ("vocals", "drums", "bass", "other") if k not in stem_files]
        if missing:
            return None, f"{label}_incomplete_outputs:{','.join(missing)}"

        # Sum drums + bass + other into clean 48 kHz instrumental stem
        inst_mix: np.ndarray | None = None
        inst_sr = 48000
        for part_key in ("drums", "bass", "other"):
            arr, sr = sf.read(str(stem_files[part_key]), dtype="float64", always_2d=True)
            inst_sr = int(sr)
            if inst_mix is None:
                inst_mix = arr.copy()
            else:
                n = min(inst_mix.shape[0], arr.shape[0])
                inst_mix = inst_mix[:n] + arr[:n]
        if inst_mix is not None:
            inst_path = out_dir / "instrumental.wav"
            sf.write(str(inst_path), inst_mix, inst_sr, subtype="PCM_24", format="WAV")
            stem_files["instrumental"] = inst_path
        return stem_files, None
    except Exception as exc:
        _log_progress(
            label,
            f"{'SubRoformer-Eco' if eco_mode else 'SubRoformer'} 48k separation failed "
            f"({type(exc).__name__}: {exc}).",
        )
        return None, f"{label}_error:{type(exc).__name__}"


def _find_stem_fission_checkpoints(
    sf_dir: Path,
    *,
    model_variant: str = "v1-Large",
) -> list[Path]:
    """Locate cached `facebook/stem-fission` `.pt` weight files for a model variant."""
    if not sf_dir.is_dir():
        return []
    prefix = f"stem-fission-{model_variant}-".lower()
    return sorted(
        path
        for path in sf_dir.rglob("*.pt")
        if path.is_file() and path.name.lower().startswith(prefix)
    )


def _tensor_to_stereo_float64(tensor_or_arr: Any) -> np.ndarray:
    """Convert a `[channels, samples]` torch tensor or NumPy array into `[samples, 2]` float64."""
    if hasattr(tensor_or_arr, "detach"):
        tensor_or_arr = tensor_or_arr.detach()
    if hasattr(tensor_or_arr, "cpu"):
        tensor_or_arr = tensor_or_arr.cpu()
    if hasattr(tensor_or_arr, "float"):
        tensor_or_arr = tensor_or_arr.float()
    if hasattr(tensor_or_arr, "numpy"):
        arr = np.asarray(tensor_or_arr.numpy(), dtype=np.float64)
    else:
        arr = np.asarray(tensor_or_arr, dtype=np.float64)

    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > 2:
        arr = arr.T
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return arr


def _try_run_stem_fission_separator(
    source_wav_path: Path,
    *,
    separation_mode: str = "stem_fission_4stem",
    out_dir: Path,
    cache_dir: Path,
    model_variant: str | None = None,
    quality: str | None = None,
) -> tuple[dict[str, Path] | None, str | None]:
    """Run Meta FAIR `facebook/stem-fission` (MIT, 7 GB bf16 VRAM) using cached weights only.

    Modes:
    - `stem_fission_4stem` / `stem_fission_large`: 4-stem (`v1-Large`) + summed `instrumental.wav`.
    - `stem_fission_fast`: 4-stem (`v1-Small`, 40x fast) + summed `instrumental.wav`.
    - `stem_fission_dereverb`: direct `dereverb-v1-Large` on an isolated vocal track (`vocals`,
      `reverb`, and `instrumental` copy of `reverb`).
    - `stem_fission_full_dereverb`: 2-stage full-mix 4-stem (`v1-Large`) followed by
      `dereverb-v1-Large` on the extracted `vocals` stem (`vocals`, `vocal_reverb`, `drums`,
      `bass`, `other`, and summed `instrumental.wav`).
    """
    sf_dir = cache_dir / "stem-fission"
    if not sf_dir.is_dir() or not any(sf_dir.iterdir()):
        return None, f"stem_fission_weights_not_cached:{sf_dir}"

    is_direct_dereverb = separation_mode == "stem_fission_dereverb"
    is_full_dereverb = separation_mode == "stem_fission_full_dereverb"
    if model_variant is not None:
        resolved_variant = model_variant
    elif is_direct_dereverb:
        resolved_variant = "dereverb-v1-Large"
    elif separation_mode == "stem_fission_fast":
        resolved_variant = "v1-Small"
    else:
        resolved_variant = "v1-Large"
    if resolved_variant not in MODAL_STEM_FISSION_MODELS:
        return None, f"stem_fission_unsupported_variant:{resolved_variant}"

    def _validate_variant_cache(variant_name: str) -> str | None:
        ckpts = _find_stem_fission_checkpoints(sf_dir, model_variant=variant_name)
        if not ckpts:
            return f"stem_fission_checkpoint_missing:{variant_name}:{sf_dir}"
        ckpt_names = [p.name.lower() for p in ckpts]
        if not any("-encoder-" in name for name in ckpt_names):
            return f"stem_fission_encoder_missing:{variant_name}:{sf_dir}"
        if variant_name == "v1-Large":
            missing_parts = [
                part
                for part in ("vocals", "drums", "bass")
                if not any(f"-{part}-" in n for n in ckpt_names)
            ]
            if missing_parts:
                return f"stem_fission_parts_missing:{','.join(missing_parts)}"
        elif not any("-separator-" in name for name in ckpt_names):
            return f"stem_fission_separator_missing:{variant_name}:{sf_dir}"
        return None

    cache_err = _validate_variant_cache(resolved_variant)
    if cache_err is not None:
        return None, cache_err
    if is_full_dereverb:
        derev_err = _validate_variant_cache("dereverb-v1-Large")
        if derev_err is not None:
            return None, derev_err

    try:
        sf_mod: Any = importlib.import_module("stem_fission")
        separator_cls: Any = getattr(sf_mod, "StemSeparator", None)
        load_audio_fn: Any = getattr(sf_mod, "load_audio", None)
        save_wav_fn: Any = getattr(sf_mod, "save_wav", None)
        if separator_cls is None or not hasattr(separator_cls, "from_pretrained"):
            return None, "stem_fission_package_not_installed"
        if not callable(load_audio_fn):
            return None, "stem_fission_load_audio_missing"
    except Exception:
        return None, "stem_fission_package_not_installed"

    resolved_quality = quality or ("highest" if resolved_variant == "v1-Small" else "medium")
    target_stems = (
        ["vocals", "reverb"] if is_direct_dereverb else ["vocals", "drums", "bass", "other"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        t0 = time.perf_counter()
        _log_progress(
            "stem_fission",
            f"Running Stem Fission ({resolved_variant}, quality={resolved_quality}) "
            f"on {source_wav_path.name}...",
        )
        separator = separator_cls.from_pretrained(
            resolved_variant,
            stems=None if is_direct_dereverb else target_stems,
            weights_dir=str(sf_dir),
            quality=resolved_quality,
        )
        waveform, sample_rate = load_audio_fn(str(source_wav_path))
        sr_int = int(sample_rate)
        outputs: dict[str, Any] = dict(separator.separate(waveform, sr_int) or {})
        _log_progress(
            "stem_fission",
            f"Stem Fission ({resolved_variant}, quality={resolved_quality}) finished in "
            f"{time.perf_counter() - t0:.1f}s (stems={sorted(outputs.keys())}).",
        )

        if is_full_dereverb and "vocals" in outputs:
            derev_quality = quality or "medium"
            t_derev = time.perf_counter()
            derev_sep = separator_cls.from_pretrained(
                "dereverb-v1-Large",
                stems=None,
                weights_dir=str(sf_dir),
                quality=derev_quality,
            )
            derev_out = dict(derev_sep.separate(outputs["vocals"], sr_int) or {})
            _log_progress(
                "stem_fission",
                f"Stem Fission (dereverb-v1-Large, quality={derev_quality}) finished in "
                f"{time.perf_counter() - t_derev:.1f}s.",
            )
            if "vocals" in derev_out:
                outputs["vocals"] = derev_out["vocals"]
            if "reverb" in derev_out:
                outputs["vocal_reverb"] = derev_out["reverb"]

        write_keys = [*target_stems, "vocal_reverb"] if is_full_dereverb else list(target_stems)
        stem_files: dict[str, Path] = {}
        for stem_key in write_keys:
            if stem_key not in outputs:
                continue
            dest = out_dir / f"{stem_key}.wav"
            stem_tensor = outputs[stem_key]
            if callable(save_wav_fn):
                save_wav_fn(str(dest), stem_tensor, sr_int)
            else:
                sf.write(
                    str(dest),
                    _tensor_to_stereo_float64(stem_tensor),
                    sr_int,
                    subtype="PCM_24",
                    format="WAV",
                )
            if dest.is_file():
                stem_files[stem_key] = dest

        missing = [k for k in target_stems if k not in stem_files]
        if missing:
            return None, f"stem_fission_incomplete_outputs:{','.join(missing)}"

        if is_direct_dereverb:
            inst_path = out_dir / "instrumental.wav"
            shutil.copy2(stem_files["reverb"], inst_path)
            stem_files["instrumental"] = inst_path
        else:
            inst_mix: np.ndarray | None = None
            inst_sr = sr_int
            for part_key in ("drums", "bass", "other"):
                arr, part_sr = sf.read(str(stem_files[part_key]), dtype="float64", always_2d=True)
                inst_sr = int(part_sr)
                if inst_mix is None:
                    inst_mix = arr.copy()
                else:
                    n = min(inst_mix.shape[0], arr.shape[0])
                    inst_mix = inst_mix[:n] + arr[:n]
            if inst_mix is not None:
                inst_path = out_dir / "instrumental.wav"
                sf.write(str(inst_path), inst_mix, inst_sr, subtype="PCM_24", format="WAV")
                stem_files["instrumental"] = inst_path
        return stem_files, None
    except Exception as exc:
        _log_progress(
            "stem_fission",
            f"Stem Fission ({resolved_variant}) separation failed ({type(exc).__name__}: {exc}).",
        )
        return None, f"stem_fission_error:{type(exc).__name__}"


def execute_modal_stem_separation(
    *,
    b2_source_key: str,
    b2_output_prefix: str,
    separation_mode: str = "four_stem",
    strict_neural: bool = True,
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    volume: Any = None,
    separator_runner: Callable[[Path, str, Path, Path], tuple[dict[str, Path] | None, str | None]]
    | None = None,
) -> dict[str, Any]:
    """Download track from B2, run RoFormer/SubRoformer/Stem Fission, upload stems."""
    total_start = time.monotonic()
    mode = _normalize_separation_mode(separation_mode)
    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    clean_prefix = b2_output_prefix.strip().strip("/") or "stems/output"
    gpu_type, compute_tier = _detect_gpu_runtime()
    is_stem_fission = mode in (
        "stem_fission_4stem",
        "stem_fission_large",
        "stem_fission_fast",
        "stem_fission_full_dereverb",
        "stem_fission_dereverb",
    )
    dataset_license_notice = (
        MODAL_SUBROFORMER_LICENSE_NOTICE
        if mode == "subroformer_4stem_48k"
        else (
            MODAL_SUBROFORMER_ECO_LICENSE_NOTICE
            if mode == "subroformer_eco_4stem_48k"
            else (MODAL_STEM_FISSION_LICENSE_NOTICE if is_stem_fission else None)
        )
    )

    _log_progress(
        "roformer_start",
        f"separation_mode={mode} strict_neural={strict_neural} "
        f"gpu={gpu_type} prefix={clean_prefix}",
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
        elif mode == "subroformer_4stem_48k":
            neural_stems, fallback_reason = _try_run_subroformer_separator(
                decoded_wav,
                out_dir=stems_dir,
                cache_dir=resolved_cache_dir,
            )
        elif mode == "subroformer_eco_4stem_48k":
            neural_stems, fallback_reason = _try_run_subroformer_separator(
                decoded_wav,
                out_dir=stems_dir,
                cache_dir=resolved_cache_dir,
                eco_mode=True,
            )
        elif is_stem_fission:
            neural_stems, fallback_reason = _try_run_stem_fission_separator(
                decoded_wav,
                separation_mode=mode,
                out_dir=stems_dir,
                cache_dir=resolved_cache_dir,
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

        is_fallback = False
        if neural_stems and "instrumental" in neural_stems:
            stem_files = neural_stems
            if mode == "subroformer_4stem_48k":
                model_mode = "subroformer_4stem_48k_gpu"
                checkpoint_label = MODAL_SUBROFORMER_REPO
            elif mode == "subroformer_eco_4stem_48k":
                model_mode = "subroformer_eco_4stem_48k_gpu"
                checkpoint_label = MODAL_SUBROFORMER_ECO_REPO
            elif mode in ("stem_fission_4stem", "stem_fission_large"):
                model_mode = "stem_fission_v1_large_gpu"
                checkpoint_label = MODAL_STEM_FISSION_REPO
            elif mode == "stem_fission_fast":
                model_mode = "stem_fission_v1_small_gpu"
                checkpoint_label = MODAL_STEM_FISSION_REPO
            elif mode == "stem_fission_full_dereverb":
                model_mode = "stem_fission_full_dereverb_gpu"
                checkpoint_label = MODAL_STEM_FISSION_REPO
            elif mode == "stem_fission_dereverb":
                model_mode = "stem_fission_dereverb_gpu"
                checkpoint_label = MODAL_STEM_FISSION_REPO
            elif mode == "four_stem":
                model_mode = "bs_roformer_htdemucs_gpu"
                checkpoint_label = f"{MODAL_ROFORMER_VOCAL_CKPT} + {MODAL_HTDEMUCS_FT_CKPT}"
            elif mode == "dereverb_clean_inst":
                model_mode = "bs_roformer_dereverb_gpu"
                checkpoint_label = MODAL_ROFORMER_VOCAL_CKPT
            else:
                model_mode = "bs_roformer_gpu"
                checkpoint_label = MODAL_ROFORMER_VOCAL_CKPT
            fallback_reason = None
        else:
            reason = fallback_reason or "roformer_unavailable"
            if mode == "subroformer_4stem_48k":
                expected_cache = resolved_cache_dir / "subroformer"
            elif mode == "subroformer_eco_4stem_48k":
                expected_cache = resolved_cache_dir / "subroformer-eco"
            elif is_stem_fission:
                expected_cache = resolved_cache_dir / "stem-fission"
            else:
                expected_cache = resolved_cache_dir / "roformer"
            if strict_neural:
                raise StrictNeuralExecutionError(
                    f"Strict Neural Mode blocked Mid/Side stem fallback for mode='{mode}' "
                    f"(reason={reason}). Expected cached checkpoints in '{expected_cache}'. "
                    "Run GitHub Actions workflow 'Warmup Modal Model Weights' "
                    "(.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode."
                )

            is_fallback = True
            fallback_reason = reason
            if mode == "subroformer_4stem_48k":
                checkpoint_label = MODAL_SUBROFORMER_REPO
            elif mode == "subroformer_eco_4stem_48k":
                checkpoint_label = MODAL_SUBROFORMER_ECO_REPO
            elif is_stem_fission:
                checkpoint_label = MODAL_STEM_FISSION_REPO
            else:
                checkpoint_label = ""
            stem_files = _dsp_midside_stem_separation_fallback(
                stereo,
                sample_rate,
                separation_mode=mode,
                out_dir=stems_dir,
            )
            if is_stem_fission:
                model_mode = "dsp_midside_stem_fission_fallback"
            elif mode == "subroformer_eco_4stem_48k":
                model_mode = "dsp_midside_subroformer_eco_fallback"
            elif mode == "subroformer_4stem_48k":
                model_mode = "dsp_midside_subroformer_fallback"
            elif mode == "dereverb_clean_inst":
                model_mode = "dsp_midside_dereverb_fallback"
            else:
                model_mode = "dsp_midside_roformer_fallback"

        # Bundle all separated stems into stems.zip
        zip_path = tmp_dir / "stems.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem_label, stem_path in sorted(stem_files.items()):
                if stem_path.is_file():
                    zf.write(stem_path, arcname=f"{stem_label}.wav")

        base_meta: dict[str, str] = {
            "engine_used": "stem_lab_roformer",
            "separation_mode": mode,
            "model_mode": model_mode,
            "is_fallback": str(is_fallback).lower(),
        }
        if dataset_license_notice:
            base_meta["dataset_license_notice"] = dataset_license_notice

        stems_b2_keys: dict[str, str] = {}
        for stem_label, stem_path in sorted(stem_files.items()):
            if stem_path.is_file():
                key = f"{clean_prefix}/{stem_label}.wav"
                uploaded = b2_client.upload_file(
                    stem_path,
                    key,
                    content_type="audio/wav",
                    metadata={**base_meta, "stem": stem_label},
                )
                stems_b2_keys[stem_label] = uploaded

        stems_zip_key = b2_client.upload_file(
            zip_path,
            f"{clean_prefix}/stems.zip",
            content_type="application/zip",
            metadata=base_meta,
        )
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "roformer_done",
            f"mode={model_mode} is_fallback={is_fallback} stems={sorted(stems_b2_keys)} "
            f"elapsed={elapsed_sec:.2f}s",
        )
        result_payload: dict[str, Any] = {
            "engine_used": "stem_lab_roformer",
            "separation_mode": mode,
            "stems_b2_keys": stems_b2_keys,
            "stems_zip_b2_key": stems_zip_key,
            "clean_instrumental_b2_key": stems_b2_keys.get("instrumental", ""),
            "vocals_b2_key": stems_b2_keys.get("vocals", ""),
            "model_mode": model_mode,
            "checkpoint": checkpoint_label,
            "is_fallback": is_fallback,
            "fallback_reason": fallback_reason,
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "gpu_type": gpu_type,
            "compute_tier": compute_tier,
            "cache_mount": str(resolved_cache_dir),
            "volume_committed": volume_committed,
            "elapsed_sec": elapsed_sec,
        }
        if dataset_license_notice:
            result_payload["dataset_license_notice"] = dataset_license_notice
        return result_payload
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


def _try_run_acestep_v15_repaint_gpu(
    source_wav_path: Path,
    output_wav_path: Path,
    *,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    creative_prompt: str,
    target_genre: str,
    cache_dir: Path,
) -> tuple[bool, str | None, str, str]:
    """Run real 48 kHz GPU section repaint using cached ACE-Step 1.5 XL Turbo weights."""
    model_dir = _resolve_engine_cache_dir("ace_step_15_xl", cache_dir)
    if not model_dir.is_dir() or not any(model_dir.iterdir()):
        return False, "acestep_repaint_weights_not_cached", "", ""

    try:
        torch_mod: Any = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            return False, "cuda_unavailable", "", ""
    except Exception:
        return False, "torch_unavailable", "", ""

    try:
        src_info = sf.info(str(source_wav_path))
        source_duration = max(1.0, float(src_info.duration))
    except Exception:
        source_duration = max(8.0, float(inpaint_end_sec))

    prompt = creative_prompt.strip() or f"{target_genre.replace('_', ' ')} club fill transition"
    outcome = _run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        source_wav_path=source_wav_path,
        output_wav_path=output_wav_path,
        prompt=prompt,
        duration_sec=source_duration,
        checkpoint_id=MODAL_ACE_STEP_XL_TURBO_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=True,
        retake_at_sec=float(inpaint_start_sec),
        repaint_end_sec=float(inpaint_end_sec),
        remix_strength=0.75,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"target_genre": target_genre},
        effective_engine="ace_step_15_xl",
    )
    if outcome is None:
        return False, "acestep_handler_unavailable", "", ""
    used_neural, fb_reason, _mode_hint, ckpt_id = outcome
    if used_neural and output_wav_path.is_file() and output_wav_path.stat().st_size > 0:
        return True, None, "ace_step_15_xl_repaint_gpu", ckpt_id or MODAL_ACE_STEP_XL_TURBO_REPO
    return False, fb_reason or "acestep_repaint_failed", "", ""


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

        neural_mode_label = "stable_audio_3_gpu"
        neural_ckpt_label = "stable-audio-3"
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
            if not used_neural:
                ace_ok, ace_fb, ace_mode, ace_ckpt = _try_run_acestep_v15_repaint_gpu(
                    decoded_wav,
                    output_wav,
                    inpaint_start_sec=start_s,
                    inpaint_end_sec=end_s,
                    creative_prompt=creative_prompt,
                    target_genre=target_genre,
                    cache_dir=resolved_cache_dir,
                )
                if ace_ok:
                    used_neural = True
                    fallback_reason = None
                    neural_mode_label = ace_mode or "ace_step_15_xl_repaint_gpu"
                    neural_ckpt_label = ace_ckpt or MODAL_ACE_STEP_XL_TURBO_REPO
                elif ace_fb and not fallback_reason:
                    fallback_reason = ace_fb

        cache_after = _snapshot_cache_state(resolved_cache_dir)
        volume_committed = _commit_volume_if_updated(volume, cache_before, cache_after)

        is_fallback = False
        if used_neural and output_wav.is_file() and output_wav.stat().st_size > 0:
            model_mode = neural_mode_label
            out_info = sf.info(str(output_wav))
            out_sr = int(out_info.samplerate)
            duration_sec = round(float(out_info.duration), 3)
            fallback_reason = None
            checkpoint_label = neural_ckpt_label
        else:
            is_fallback = True
            checkpoint_label = ""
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
                "is_fallback": str(is_fallback).lower(),
            },
        )
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "inpaint_done",
            f"mode={model_mode} is_fallback={is_fallback} window=[{start_s:.2f}s, {end_s:.2f}s] "
            f"elapsed={elapsed_sec:.2f}s",
        )
        return {
            "engine_used": "stable_audio_3_inpaint",
            "inpaint_start_sec": round(start_s, 3),
            "inpaint_end_sec": round(end_s, 3),
            "b2_output_key": uploaded_key,
            "model_mode": model_mode,
            "checkpoint": checkpoint_label,
            "is_fallback": is_fallback,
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


def inspect_model_cache_inventory(
    cache_dir: Path | None = None,
    *,
    last_warmup_target: str | None = None,
    updated_utc: str | None = None,
) -> dict[str, Any]:
    """Scan `/models_cache` directories + `/models_cache/loras` and return JSON inventory."""
    root = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    ts = updated_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    model_specs = {
        "roformer": {
            "label": "BS-RoFormer + HTDemucs FT",
            "path": root / "roformer",
            "checkpoints": [
                MODAL_ROFORMER_VOCAL_CKPT,
                MODAL_ROFORMER_DEREVERB_CKPT,
                MODAL_HTDEMUCS_FT_CKPT,
            ],
        },
        "subroformer": {
            "label": "SubRoformer 48kHz 4-Stem",
            "path": root / "subroformer",
            "repo_id": MODAL_SUBROFORMER_REPO,
            "dataset_license_notice": MODAL_SUBROFORMER_LICENSE_NOTICE,
        },
        "subroformer_eco": {
            "label": "SubRoformer-Eco (Ramen, 0.92 GB VRAM, MIT/CC-BY-4.0 FT)",
            "path": root / "subroformer-eco",
            "repo_id": MODAL_SUBROFORMER_ECO_REPO,
            "dataset_license_notice": MODAL_SUBROFORMER_ECO_LICENSE_NOTICE,
        },
        "stem_fission": {
            "label": "Stem Fission (v1-Large / v1-Small / Dereverb, MIT)",
            "path": root / "stem-fission",
            "repo_id": MODAL_STEM_FISSION_REPO,
            "license_notice": MODAL_STEM_FISSION_LICENSE_NOTICE,
        },
        "ace_step_xl_turbo": {
            "label": "ACE-Step 1.5 XL Turbo",
            "path": root / "acestep-v15-xl-turbo",
            "repo_id": MODAL_ACE_STEP_XL_TURBO_REPO,
        },
        "ace_step_xl_sft": {
            "label": "ACE-Step 1.5 XL-SFT (50-Step CFG Studio Fidelity)",
            "path": root / "acestep-v15-xl-sft",
            "repo_id": MODAL_ACE_STEP_XL_SFT_REPO,
            "license_notice": MODAL_ACE_STEP_XL_SFT_LICENSE_NOTICE,
        },
        "scragvae": {
            "label": "ScragVAE (MIT Crisp >6 kHz Decoder for ACE-Step 1.5)",
            "path": root / "acestep-v15-core" / "scragvae",
            "repo_id": MODAL_SCRAGVAE_REPO,
            "license_notice": MODAL_SCRAGVAE_LICENSE_NOTICE,
        },
        "ace_music_v1_flash": {
            "label": "ACE-Music V1 Flash",
            "path": root / "ace-music-v1-flash",
            "repo_id": MODAL_ACE_MUSIC_FLASH_REPO,
            "license_notice": MODAL_ACE_MUSIC_FLASH_LICENSE_NOTICE,
        },
        "ace_music_v1_flash_audio_encoder": {
            "label": "ACE-Music V1 Flash Audio-Encoder (--style + Hissyfilter)",
            "path": root / "ace-music-v1-flash" / "audio-encoder",
            "repo_id": MODAL_ACE_MUSIC_FLASH_MS2_REPO,
            "license_notice": MODAL_ACE_MUSIC_FLASH_LICENSE_NOTICE,
        },
        "mrt3": {
            "label": "Magenta RT3",
            "path": root / "mrt3",
            "repo_id": MODAL_MRT3_REPO,
        },
        "sheetsage2": {
            "label": "SheetSage2 + MERT-v2-FullSong (Audio-to-ABC)",
            "path": root / "sheetsage2",
            "repo_id": MODAL_SHEETSAGE2_REPO,
            "license_notice": MODAL_SHEETSAGE2_LICENSE_NOTICE,
        },
        "clap2_l": {
            "label": "CLAP2-L + TuneJury B1L (Audio-Text & Preference Critic)",
            "path": root / "clap2-l",
            "repo_id": MODAL_CLAP2_REPO,
            "license_notice": MODAL_CLAP2_LICENSE_NOTICE,
        },
        "humaneness_jukebox_12": {
            "label": "LAION Humaneness-Jukebox 1.2 (MixGRPO + DPO)",
            "path": root / "humaneness-jukebox-1.2",
            "repo_id": MODAL_HUMANENESS_JUKEBOX_12_REPO,
            "license_notice": MODAL_HUMANENESS_JUKEBOX_12_LICENSE_NOTICE,
        },
        "laion_497_aesthetics": {
            "label": "LAION CLAP2-M 497 Subgenre Aesthetics",
            "path": root / "laion-497-aesthetics",
            "repo_id": MODAL_LAION_497_AESTHETICS_REPO,
        },
        "universr_48k": {
            "label": "UniverSR 48kHz Full-Mix Restoration (CC-BY 4.0)",
            "path": root / "universr",
            "repo_id": MODAL_UNIVERSR_REPO,
        },
        "dettato_midi": {
            "label": "Dettato Multi-Track Audio-to-MIDI (Apache-2.0)",
            "path": root / "dettato",
            "repo_id": MODAL_DETTATO_REPO,
        },
    }

    models_inventory: dict[str, Any] = {}
    total_bytes = 0
    for key, spec in model_specs.items():
        path = spec["path"]
        assert isinstance(path, Path)
        file_count, byte_count = _snapshot_cache_state(path)
        total_bytes += byte_count
        models_inventory[key] = {
            "label": spec["label"],
            "cache_dir": str(path),
            "cached": file_count > 0,
            "file_count": file_count,
            "size_gb": round(byte_count / (1024.0**3), 4),
        }
        if key == "clap2_l":
            models_inventory[key]["tunejury_b1l_cached"] = (
                path / MODAL_TUNEJURY_B1L_FILE
            ).is_file()
            models_inventory[key]["tunejury_license_notice"] = MODAL_TUNEJURY_LICENSE_NOTICE
        if "repo_id" in spec:
            models_inventory[key]["repo_id"] = spec["repo_id"]
        if "checkpoints" in spec:
            models_inventory[key]["checkpoints"] = spec["checkpoints"]
        if "dataset_license_notice" in spec:
            models_inventory[key]["dataset_license_notice"] = spec["dataset_license_notice"]
        if "license_notice" in spec:
            models_inventory[key]["license_notice"] = spec["license_notice"]

    loras_dir = root / "loras"
    loras: list[dict[str, Any]] = []
    if loras_dir.is_dir():
        for item in sorted(loras_dir.iterdir(), key=lambda p: p.name.lower()):
            if item.name.startswith("."):
                continue
            if item.is_file() and item.suffix.lower() == ".safetensors":
                sz = item.stat().st_size
                total_bytes += sz
                loras.append(
                    {
                        "name": item.stem,
                        "filename": item.name,
                        "adapter_type": "safetensors",
                        "size_mb": round(sz / (1024.0**2), 3),
                    }
                )
            elif item.is_dir():
                has_cfg = (item / "adapter_config.json").is_file()
                has_weights = any(item.glob("*.safetensors"))
                if not (has_cfg and has_weights):
                    continue
                dir_bytes = sum(p.stat().st_size for p in item.rglob("*") if p.is_file())
                total_bytes += dir_bytes
                entry: dict[str, Any] = {
                    "name": item.name,
                    "filename": item.name,
                    "adapter_type": "peft_lora",
                    "size_mb": round(dir_bytes / (1024.0**2), 3),
                }
                manifest_file = item / "lora_manifest.json"
                if manifest_file.is_file():
                    with contextlib.suppress(OSError, json.JSONDecodeError):
                        raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                        if isinstance(raw_manifest, Mapping):
                            for key in (
                                "adapter_type",
                                "base_model",
                                "base_variant",
                                "lora_rank",
                                "completed_steps",
                                "initial_loss",
                                "final_loss",
                                "copyright_clean",
                                "provenance",
                                "source_shortlist_count",
                                "updated_utc",
                            ):
                                if key in raw_manifest:
                                    entry[key] = raw_manifest[key]
                loras.append(entry)

    return {
        "schema_version": "1.0",
        "updated_utc": ts,
        "cache_mount": str(root),
        "last_warmup_target": last_warmup_target,
        "total_size_gb": round(total_bytes / (1024.0**3), 4),
        "models": models_inventory,
        "loras": loras,
    }


def execute_modal_warmup_weights(
    target: str = "roformer",
    *,
    hf_token: str | None = None,
    cache_dir: Path | None = None,
    volume: Any = None,
    hf_downloader: Callable[[str, Path, str | None], None] | None = None,
    roformer_loader: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Download requested neural checkpoints into `/models_cache`, commit volume, return status."""
    cleaned_target = (target or "roformer").strip().lower()
    if cleaned_target not in MODAL_WARMUP_TARGETS:
        raise ValueError(
            f"Unsupported warmup target '{target}'; expected one of {MODAL_WARMUP_TARGETS}"
        )

    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    (resolved_cache_dir / "loras").mkdir(parents=True, exist_ok=True)
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None

    targets_to_run = (
        ("roformer", "subroformer", "ace_step_xl_turbo", "ace_music_v1_flash", "mrt3")
        if cleaned_target == "all_core"
        else (cleaned_target,)
    )
    _log_progress("warmup_start", f"target={cleaned_target} targets={list(targets_to_run)}")
    results: dict[str, str] = {}

    def _default_hf_download(repo_id: str, dest: Path, auth_token: str | None) -> None:
        hf_hub: Any = importlib.import_module("huggingface_hub")
        dest.mkdir(parents=True, exist_ok=True)
        hf_hub.snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest),
            token=auth_token,
        )

    def _default_roformer_load(model_dir: Path, ckpt_name: str) -> None:
        sep_mod: Any = importlib.import_module("audio_separator.separator")
        separator_cls: Any = sep_mod.Separator
        model_dir.mkdir(parents=True, exist_ok=True)
        sep = separator_cls(model_file_dir=str(model_dir), output_format="WAV", sample_rate=48000)
        sep.load_model(model_filename=ckpt_name)

    dl_fn = hf_downloader if hf_downloader is not None else _default_hf_download
    rof_fn = roformer_loader if roformer_loader is not None else _default_roformer_load

    for item in targets_to_run:
        if item == "roformer":
            roformer_dir = resolved_cache_dir / "roformer"
            roformer_dir.mkdir(parents=True, exist_ok=True)
            for ckpt in (
                MODAL_ROFORMER_VOCAL_CKPT,
                MODAL_ROFORMER_DEREVERB_CKPT,
                MODAL_HTDEMUCS_FT_CKPT,
            ):
                _log_progress("warmup_roformer", f"Loading checkpoint '{ckpt}' into {roformer_dir}")
                rof_fn(roformer_dir, ckpt)
            results["roformer"] = "cached"
        elif item == "subroformer":
            dest = resolved_cache_dir / "subroformer"
            _log_progress("warmup_hf", f"Downloading {MODAL_SUBROFORMER_REPO} -> {dest}")
            dl_fn(MODAL_SUBROFORMER_REPO, dest, token)
            results["subroformer"] = "cached"
        elif item == "subroformer_eco":
            dest = resolved_cache_dir / "subroformer-eco"
            _log_progress("warmup_hf", f"Downloading {MODAL_SUBROFORMER_ECO_REPO} -> {dest}")
            dl_fn(MODAL_SUBROFORMER_ECO_REPO, dest, token)
            results["subroformer_eco"] = "cached"
        elif item == "stem_fission":
            dest = resolved_cache_dir / "stem-fission"
            _log_progress("warmup_hf", f"Downloading {MODAL_STEM_FISSION_REPO} -> {dest}")
            dl_fn(MODAL_STEM_FISSION_REPO, dest, token)
            results["stem_fission"] = "cached"
        elif item == "ace_step_xl_turbo":
            dest = resolved_cache_dir / "acestep-v15-xl-turbo"
            _log_progress("warmup_hf", f"Downloading {MODAL_ACE_STEP_XL_TURBO_REPO} -> {dest}")
            dl_fn(MODAL_ACE_STEP_XL_TURBO_REPO, dest, token)
            if hf_downloader is None:
                _ensure_acestep_v15_core_components(resolved_cache_dir, ensure_5hz_lm=True)
            results["ace_step_xl_turbo"] = "cached"
        elif item == "ace_step_xl_sft":
            dest = resolved_cache_dir / "acestep-v15-xl-sft"
            _log_progress("warmup_hf", f"Downloading {MODAL_ACE_STEP_XL_SFT_REPO} -> {dest}")
            dl_fn(MODAL_ACE_STEP_XL_SFT_REPO, dest, token)
            if hf_downloader is None:
                _ensure_acestep_v15_core_components(resolved_cache_dir, ensure_5hz_lm=True)
            results["ace_step_xl_sft"] = "cached"
        elif item == "ace_step_xl_base":
            dest = resolved_cache_dir / "acestep-v15-xl-base"
            _log_progress("warmup_hf", f"Downloading {MODAL_ACE_STEP_XL_BASE_REPO} -> {dest}")
            dl_fn(MODAL_ACE_STEP_XL_BASE_REPO, dest, token)
            if hf_downloader is None:
                _ensure_acestep_v15_core_components(resolved_cache_dir, ensure_5hz_lm=True)
            results["ace_step_xl_base"] = "cached"
        elif item == "ace_step_lm_4b":
            dest = resolved_cache_dir / "acestep-v15-core" / MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME
            _log_progress("warmup_hf", f"Downloading {MODAL_ACE_STEP_5HZ_LM_4B_REPO} -> {dest}")
            dl_fn(MODAL_ACE_STEP_5HZ_LM_4B_REPO, dest, token)
            results["ace_step_lm_4b"] = "cached"
        elif item == "scragvae":
            dest = resolved_cache_dir / "acestep-v15-core" / "scragvae"
            _log_progress("warmup_hf", f"Downloading {MODAL_SCRAGVAE_REPO} -> {dest}")
            dl_fn(MODAL_SCRAGVAE_REPO, dest, token)
            results["scragvae"] = "cached"
        elif item == "ace_music_v1_flash":
            dest = resolved_cache_dir / "ace-music-v1-flash"
            _log_progress("warmup_hf", f"Downloading {MODAL_ACE_MUSIC_FLASH_REPO} -> {dest}")
            dl_fn(MODAL_ACE_MUSIC_FLASH_REPO, dest, token)
            results["ace_music_v1_flash"] = "cached"
        elif item == "ace_music_v1_flash_audio_encoder":
            enc_root = resolved_cache_dir / "ace-music-v1-flash" / "audio-encoder"
            for sub_name, repo_id in (
                ("ms2", MODAL_ACE_MUSIC_FLASH_MS2_REPO),
                ("tokenizer", MODAL_ACE_MUSIC_FLASH_TOKENIZER_REPO),
                ("hissyfilter", MODAL_ACE_MUSIC_FLASH_HISSYFILTER_REPO),
            ):
                sub_dest = enc_root / sub_name
                _log_progress("warmup_hf", f"Downloading {repo_id} -> {sub_dest}")
                dl_fn(repo_id, sub_dest, token)
            results["ace_music_v1_flash_audio_encoder"] = "cached"
        elif item == "mrt3":
            dest = resolved_cache_dir / "mrt3"
            _log_progress("warmup_hf", f"Downloading {MODAL_MRT3_REPO} -> {dest}")
            dl_fn(MODAL_MRT3_REPO, dest, token)
            results["mrt3"] = "cached"
        elif item == "sheetsage2":
            ss_dest = resolved_cache_dir / "sheetsage2" / "SheetSage2"
            mert_dest = resolved_cache_dir / "sheetsage2" / "MERT-v2-FullSong"
            _log_progress("warmup_hf", f"Downloading {MODAL_SHEETSAGE2_REPO} -> {ss_dest}")
            dl_fn(MODAL_SHEETSAGE2_REPO, ss_dest, token)
            _log_progress("warmup_hf", f"Downloading {MODAL_SHEETSAGE2_MERT_REPO} -> {mert_dest}")
            dl_fn(MODAL_SHEETSAGE2_MERT_REPO, mert_dest, token)
            results["sheetsage2"] = "cached"
        elif item == "clap2_l":
            dest = resolved_cache_dir / "clap2-l"
            _log_progress("warmup_hf", f"Downloading {MODAL_CLAP2_REPO} -> {dest}")
            dl_fn(MODAL_CLAP2_REPO, dest, token)
            if hf_downloader is None:
                with contextlib.suppress(Exception):
                    hf_hub: Any = importlib.import_module("huggingface_hub")
                    _log_progress(
                        "warmup_hf",
                        f"Downloading {MODAL_TUNEJURY_REPO}/{MODAL_TUNEJURY_B1L_FILE} -> {dest}",
                    )
                    hf_hub.hf_hub_download(
                        repo_id=MODAL_TUNEJURY_REPO,
                        filename=MODAL_TUNEJURY_B1L_FILE,
                        local_dir=str(dest),
                        token=token,
                    )
            results["clap2_l"] = "cached"
        elif item == "humaneness_jukebox_12":
            dest = resolved_cache_dir / "humaneness-jukebox-1.2"
            _log_progress("warmup_hf", f"Downloading {MODAL_HUMANENESS_JUKEBOX_12_REPO} -> {dest}")
            dl_fn(MODAL_HUMANENESS_JUKEBOX_12_REPO, dest, token)
            results["humaneness_jukebox_12"] = "cached"
        elif item == "laion_497_aesthetics":
            dest = resolved_cache_dir / "laion-497-aesthetics"
            _log_progress("warmup_hf", f"Downloading {MODAL_LAION_497_AESTHETICS_REPO} -> {dest}")
            dl_fn(MODAL_LAION_497_AESTHETICS_REPO, dest, token)
            if hf_downloader is None:
                with contextlib.suppress(Exception):
                    clap2m_dest = resolved_cache_dir / "clap2-m"
                    _log_progress("warmup_hf", f"Downloading {MODAL_CLAP2M_REPO} -> {clap2m_dest}")
                    dl_fn(MODAL_CLAP2M_REPO, clap2m_dest, token)
            results["laion_497_aesthetics"] = "cached"
        elif item == "universr_48k":
            dest = resolved_cache_dir / "universr"
            _log_progress("warmup_hf", f"Downloading {MODAL_UNIVERSR_REPO} -> {dest}")
            dl_fn(MODAL_UNIVERSR_REPO, dest, token)
            results["universr_48k"] = "cached"
        elif item == "dettato_midi":
            dest = resolved_cache_dir / "dettato"
            _log_progress("warmup_hf", f"Downloading {MODAL_DETTATO_REPO} -> {dest}")
            dl_fn(MODAL_DETTATO_REPO, dest, token)
            results["dettato_midi"] = "cached"

    commit_fn = getattr(volume, "commit", None)
    volume_committed = False
    if callable(commit_fn):
        commit_fn()
        volume_committed = True
        _log_progress("warmup_commit", "Committed /models_cache Volume v2 after weight warmup.")

    inventory = inspect_model_cache_inventory(
        resolved_cache_dir,
        last_warmup_target=cleaned_target,
    )
    inventory["warmup_results"] = results
    inventory["volume_committed"] = volume_committed
    return inventory


def execute_noncommercial_experimental_tool(
    tool_id: str,
    audio_path: Path,
    output_dir: Path,
    *,
    allow_noncommercial_private_prep: bool = False,
) -> dict[str, Any]:
    """Quarantined runner for CC-BY-NC 4.0 tools (`facebook/DeFormer`, `MuScriptor`).

    ALWAYS refuses execution unless `allow_noncommercial_private_prep=True` is explicitly
    provided for private DJ prep only, and stamps every output `NON_COMMERCIAL_PRIVATE_PREP_ONLY`.
    """
    spec = enforce_noncommercial_private_prep_guard(
        tool_id,
        allow_noncommercial_private_prep=allow_noncommercial_private_prep,
    )
    if not audio_path.is_file():
        raise FileNotFoundError(f"Source audio not found: {audio_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp_file = output_dir / f"{audio_path.stem}.{NONCOMMERCIAL_PRIVATE_PREP_STAMP}.txt"
    stamp_file.write_text(
        f"STAMP={NONCOMMERCIAL_PRIVATE_PREP_STAMP}\n"
        f"TOOL={tool_id}\n"
        f"REPO={spec['repo_id']}\n"
        f"LICENSE={spec['license']}\n"
        "COMMERCIAL_RELEASE_ALLOWED=false\n",
        encoding="utf-8",
    )
    return {
        "tool_id": tool_id.strip().lower(),
        "repo_id": spec["repo_id"],
        "task": spec["task"],
        "upstream_license": spec["license"],
        "license_stamp": NONCOMMERCIAL_PRIVATE_PREP_STAMP,
        "commercial_release_allowed": False,
        "output_dir": str(output_dir),
        "license_stamp_file": str(stamp_file),
    }


def execute_modal_stemfx_transfer(
    *,
    stem_b2_keys: Mapping[str, str],
    ref_b2_keys: Sequence[str],
    b2_output_key: str,
    weights: Sequence[float] | None = None,
    target_genre: str = "uk_garage",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    passthrough: bool = False,
) -> dict[str, Any]:
    """Download 4 stems + refs from B2, run StemFX + MultiAFx transfer, upload mix to B2."""
    from packages.workers.stemfx_bridge import apply_stemfx_transfer

    total_start = time.monotonic()
    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-stemfx-"))
    try:
        local_stems: dict[str, Path] = {}
        for role, key in stem_b2_keys.items():
            dest = tmp_dir / "stems" / f"{role}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            b2_client.download_file(key, dest)
            local_stems[role] = dest

        local_refs: list[Path] = []
        for idx, ref_key in enumerate(ref_b2_keys):
            dest = tmp_dir / "refs" / f"ref_{idx}_{Path(ref_key).name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            b2_client.download_file(ref_key, dest)
            local_refs.append(dest)

        out_wav = tmp_dir / "stemfx_mix.wav"
        res = apply_stemfx_transfer(
            local_stems,
            local_refs,
            weights,
            out_wav,
            target_genre=target_genre,
            cache_dir=resolved_cache_dir,
            passthrough=passthrough,
        )
        uploaded_key = ""
        if res.applied and out_wav.is_file():
            uploaded_key = b2_client.upload_file(
                out_wav,
                b2_output_key,
                content_type="audio/wav",
                metadata={
                    "stage": "stemfx_transfer",
                    "mode": res.mode,
                    "checkpoint": res.checkpoint,
                },
            )
        payload = res.to_dict()
        payload["b2_output_key"] = uploaded_key
        payload["elapsed_sec"] = round(time.monotonic() - total_start, 3)
        return payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_modal_lavasr_vocal_restore(
    *,
    b2_vocal_key: str,
    b2_output_key: str,
    stem_role: str = "vocals",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Download isolated vocal stem from B2, run LavaSR v2 restoration, upload 48 kHz WAV."""
    from packages.workers.stemfx_bridge import (
        enforce_lavasr_vocal_stem_only,
        restore_vocal_stem_lavasr,
    )

    verified_role = enforce_lavasr_vocal_stem_only(stem_role)
    total_start = time.monotonic()
    resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
    b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-lavasr-"))
    try:
        local_vocal = tmp_dir / (Path(b2_vocal_key).name or "vocals.wav")
        b2_client.download_file(b2_vocal_key, local_vocal)
        out_wav = tmp_dir / "vocals_lavasr_48k.wav"
        res = restore_vocal_stem_lavasr(
            local_vocal,
            out_wav,
            stem_role=verified_role,
            cache_dir=resolved_cache_dir,
        )
        uploaded_key = b2_client.upload_file(
            out_wav,
            b2_output_key,
            content_type="audio/wav",
            metadata={
                "stage": "lavasr_vocal_restore",
                "stem_role": verified_role,
                "mode": res.mode,
                "license": res.license,
            },
        )
        payload = res.to_dict()
        payload["b2_output_key"] = uploaded_key
        payload["elapsed_sec"] = round(time.monotonic() - total_start, 3)
        return payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _transcribe_audio_to_abc_offline_fallback(
    audio_path: Path,
    *,
    mode: Literal["full", "melody"] = "full",
) -> str:
    """Deterministic offline DSP pitch-contour Audio-to-ABC fallback for unit tests & CPU mode."""
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = np.mean(samples, axis=1)
    duration_sec = max(1.0, len(mono) / float(max(1, sr)))
    bpm = 128
    bar_sec = 4.0 * (60.0 / bpm)
    num_bars = max(2, min(16, round(duration_sec / bar_sec)))
    chords = ["Am7", "Fmaj7", "Cmaj7", "G"]
    scale_midis = [57, 60, 62, 64, 67, 69, 72]
    midi_to_abc_am = {57: "A,", 60: "C", 62: "D", 64: "E", 67: "G", 69: "A", 72: "c"}

    vocal_bars: list[str] = []
    ins_bars: list[str] = []
    bar_samples = max(1, len(mono) // num_bars)
    for b_idx in range(num_bars):
        seg = mono[b_idx * bar_samples : (b_idx + 1) * bar_samples]
        chord = chords[b_idx % len(chords)]
        notes_in_bar: list[str] = []
        sub_len = max(1, len(seg) // 4)
        for q in range(4):
            chunk = seg[q * sub_len : (q + 1) * sub_len]
            if len(chunk) >= 64:
                spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
                freqs = np.fft.rfftfreq(len(chunk), d=1.0 / float(max(1, sr)))
                band = (freqs >= 110.0) & (freqs <= 880.0)
                if np.any(band) and float(np.max(spec[band])) > 1e-6:
                    peak_hz = float(freqs[band][int(np.argmax(spec[band]))])
                    est_midi = round(69.0 + 12.0 * float(np.log2(max(peak_hz, 55.0) / 440.0)))
                    chosen = min(scale_midis, key=lambda m: abs(m - est_midi))
                else:
                    chosen = scale_midis[(b_idx + q) % len(scale_midis)]
            else:
                chosen = scale_midis[(b_idx + q) % len(scale_midis)]
            pitch_str = midi_to_abc_am[chosen]
            notes_in_bar.append(f"{pitch_str}2")
        vocal_bars.append(f'"{chord}" ' + " ".join(notes_in_bar) + " |")
        ins_bars.append(f'"{chord}" A,2 E2 A2 E2 |')

    lines = [
        "X:1",
        f"T:{audio_path.stem} (Offline DSP Transcription)",
        "M:4/4",
        "L:1/8",
        f"Q:1/4={bpm}",
        "K:Am",
        "V: Vocal",
    ]
    for i in range(0, len(vocal_bars), 4):
        lines.append(" ".join(vocal_bars[i : i + 4]))
    if mode == "full":
        lines.append("V: Ins")
        for i in range(0, len(ins_bars), 4):
            lines.append(" ".join(ins_bars[i : i + 4]))
    return "\n".join(lines) + "\n"


def execute_modal_transcribe_audio_to_abc(
    *,
    b2_source_key: str = "",
    mode: Literal["full", "melody"] = "full",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    audio_path: Path | None = None,
    sheetsage_runner: Callable[[Path, str, Path], str] | None = None,
) -> dict[str, Any]:
    """Optional SheetSage2 Audio-to-ABC hook backed by `/models_cache/sheetsage2`.

    Supports `mode="full"` (dual-track `V: Vocal` + `V: Ins`) and `mode="melody"` (`V: Vocal`
    only), with a clean deterministic offline fallback for unit tests and uncached dev setups.
    """
    if mode not in ("full", "melody"):
        raise ValueError(f"Unsupported SheetSage2 mode '{mode}'; expected 'full' or 'melody'")

    total_start = time.monotonic()
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    sheetsage_dir = resolved_cache_dir / "sheetsage2"
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-sheetsage2-"))
    try:
        if audio_path is not None:
            local_audio = audio_path
            if not local_audio.is_file():
                raise FileNotFoundError(f"Source audio not found: {local_audio}")
        else:
            if not b2_source_key.strip():
                raise ValueError("Either b2_source_key or audio_path must be provided")
            resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
            b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
            local_audio = tmp_dir / (Path(b2_source_key).name or "source.wav")
            b2_client.download_file(b2_source_key, local_audio)

        abc_text = ""
        model_mode = "sheetsage2_offline_dsp_fallback"
        is_fallback = True

        if sheetsage_runner is not None:
            abc_text = str(sheetsage_runner(local_audio, mode, sheetsage_dir) or "").strip()
            if abc_text:
                model_mode = "sheetsage2_gpu"
                is_fallback = False
        else:
            infer_script = sheetsage_dir / "SheetSage2" / "infer.py"
            if infer_script.is_file():
                out_abc = tmp_dir / "transcribed.abc"
                cmd = [
                    sys.executable,
                    str(infer_script),
                    "--audio",
                    str(local_audio),
                    "--mode",
                    mode,
                    "--output",
                    str(out_abc),
                ]
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=MODAL_DEFAULT_TIMEOUT_SEC,
                )
                if proc.returncode == 0 and out_abc.is_file():
                    abc_text = out_abc.read_text(encoding="utf-8").strip()
                    if abc_text:
                        model_mode = "sheetsage2_gpu"
                        is_fallback = False

        if not abc_text:
            abc_text = _transcribe_audio_to_abc_offline_fallback(local_audio, mode=mode)

        return {
            "abc_score": abc_text,
            "mode": mode,
            "model_mode": model_mode,
            "is_fallback": is_fallback,
            "cache_dir": str(sheetsage_dir),
            "repo_id": MODAL_SHEETSAGE2_REPO,
            "license_notice": MODAL_SHEETSAGE2_LICENSE_NOTICE,
            "elapsed_sec": round(time.monotonic() - total_start, 3),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_modal_clap2_score(
    *,
    b2_candidate_key: str = "",
    b2_anchor_key: str = "",
    text_prompt: str = "",
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    s3_client: Any = None,
    candidate_audio_path: Path | None = None,
    anchor_audio_path: Path | None = None,
    scorer: Callable[[Path, Path | None, str], tuple[float | None, float | None]] | None = None,
) -> dict[str, Any]:
    """Score candidate vs anchor/text using CLAP2-L (`laion/clap2-large-audioxl-s1B`, Apache-2.0).

    Uses `open_clip_torch>=4.2.1` (32 kHz mono resample, 30 s segment pooling, <=2.8 GB VRAM on
    Modal L4) with clean deterministic spectral fallback and guaranteed `try/finally` cleanup.
    """
    from packages.workers.clap2_scorer import (
        CLAP2_MAX_SEGMENT_SEC,
        CLAP2_SAMPLE_RATE_HZ,
        compute_clap2_metrics,
    )

    total_start = time.monotonic()
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-worker-"))
    try:
        if candidate_audio_path is not None:
            local_cand = candidate_audio_path
            if not local_cand.is_file():
                raise FileNotFoundError(f"Candidate audio not found: {local_cand}")
            local_anchor = anchor_audio_path
        else:
            if not b2_candidate_key.strip():
                raise ValueError("Either b2_candidate_key or candidate_audio_path must be provided")
            resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
            b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
            local_cand = tmp_dir / (Path(b2_candidate_key).name or "candidate.wav")
            b2_client.download_file(b2_candidate_key, local_cand)
            local_anchor = None
            if b2_anchor_key.strip():
                local_anchor = tmp_dir / (Path(b2_anchor_key).name or "anchor.wav")
                b2_client.download_file(b2_anchor_key, local_anchor)

        metrics = compute_clap2_metrics(
            local_cand,
            anchor_audio_path=local_anchor,
            text_prompt=text_prompt,
            cache_dir=resolved_cache_dir,
            scorer=scorer,
        )
        is_fallback = metrics.source == "deterministic_spectral_fallback"
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "clap2",
            f"Completed CLAP2-L scoring in {elapsed_sec:.2f}s "
            f"(source={metrics.source}, anchor_sim={metrics.anchor_sim}, "
            f"text_sim={metrics.text_sim}, tunejury={metrics.tunejury_preference_score}, "
            f"fallback_reason={metrics.fallback_reason or 'none'}).",
        )
        return {
            "anchor_sim": metrics.anchor_sim,
            "text_sim": metrics.text_sim,
            "tunejury_preference_score": metrics.tunejury_preference_score,
            "model_id": metrics.model_id,
            "model_mode": metrics.source,
            "is_fallback": is_fallback,
            "fallback_reason": metrics.fallback_reason,
            "repo_id": MODAL_CLAP2_REPO,
            "license": MODAL_CLAP2_LICENSE,
            "license_notice": MODAL_CLAP2_LICENSE_NOTICE,
            "vram_budget_gb": MODAL_CLAP2_MAX_VRAM_GB,
            "sample_rate_internal_hz": CLAP2_SAMPLE_RATE_HZ,
            "max_segment_sec": CLAP2_MAX_SEGMENT_SEC,
            "cache_dir": str(resolved_cache_dir / "clap2-l"),
            "elapsed_sec": elapsed_sec,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_modal_clap2_batch_rank(
    *,
    volume_candidate_paths: Sequence[str] | None = None,
    b2_candidate_keys: Sequence[str] | None = None,
    candidate_audio_paths: Sequence[Path] | None = None,
    text_prompt: str = "",
    target_genre: str = "uk_garage",
    crate_centroid: Sequence[float] | None = None,
    kept_centroid: Sequence[float] | None = None,
    killed_centroid: Sequence[float] | None = None,
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    volume: Any = None,
    s3_client: Any = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
    return_embeddings: bool = False,
) -> dict[str, Any]:
    """Batch-score Best-of-N candidates with GPU CLAP2-L + TuneJury B1L (+ LAION 497).

    Accepts Modal Volume paths (after `volume.reload()`), B2/volume staging keys, or local
    paths for deterministic offline tests. Always cleans up temporary files in `try/finally`.
    """
    from packages.workers.clap2_scorer import score_clap2_candidate_batch

    total_start = time.monotonic()
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    if volume is not None and hasattr(volume, "reload") and callable(volume.reload):
        with contextlib.suppress(Exception):
            volume.reload()

    hf_cache_dir = resolved_cache_dir / "hf"
    clap2m_dir = resolved_cache_dir / "clap2-m"
    had_clap2m_cache = (clap2m_dir.is_dir() and any(clap2m_dir.iterdir())) or (
        hf_cache_dir.is_dir() and any(hf_cache_dir.iterdir())
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-batch-worker-"))
    try:
        local_paths: list[Path] = []
        if candidate_audio_paths:
            for p in candidate_audio_paths:
                cand_p = Path(p)
                if cand_p.is_file():
                    local_paths.append(cand_p)
        elif volume_candidate_paths:
            for raw_p in volume_candidate_paths:
                cand_p = Path(str(raw_p))
                if cand_p.is_file():
                    local_paths.append(cand_p)
        elif b2_candidate_keys:
            resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
            b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
            for idx, key in enumerate(b2_candidate_keys):
                if not str(key).strip():
                    continue
                dst = tmp_dir / f"cand_{idx}_{Path(str(key)).name or 'audio.wav'}"
                b2_client.download_file(str(key), dst)
                if dst.is_file():
                    local_paths.append(dst)

        if not local_paths:
            raise ValueError("No readable candidate audio inputs supplied for CLAP2 batch ranking")

        items = score_clap2_candidate_batch(
            local_paths,
            text_prompt=text_prompt,
            target_genre=target_genre,
            crate_centroid=crate_centroid,
            kept_centroid=kept_centroid,
            killed_centroid=killed_centroid,
            cache_dir=resolved_cache_dir,
            open_clip_module=open_clip_module,
            torch_module=torch_module,
            return_embeddings=return_embeddings,
        )
        if (
            not had_clap2m_cache
            and volume is not None
            and hasattr(volume, "commit")
            and callable(volume.commit)
            and (
                (clap2m_dir.is_dir() and any(clap2m_dir.iterdir()))
                or (hf_cache_dir.is_dir() and any(hf_cache_dir.iterdir()))
            )
        ):
            with contextlib.suppress(Exception):
                volume.commit()

        sources = {it.source for it in items}
        has_laion497 = any(it.laion_497_score is not None for it in items)
        if "clap2_l_open_clip" in sources:
            model_mode = "clap2_l_laion497_open_clip" if has_laion497 else "clap2_l_open_clip"
        else:
            model_mode = items[0].source if items else "deterministic_spectral_fallback"
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "clap2",
            f"Completed batch CLAP2-L ranking ({len(items)} candidates, mode={model_mode}) "
            f"in {elapsed_sec:.2f}s.",
        )
        return {
            "candidates": [it.to_dict() for it in items],
            "num_candidates": len(items),
            "model_mode": model_mode,
            "is_fallback": model_mode == "deterministic_spectral_fallback",
            "repo_id": MODAL_CLAP2_REPO,
            "license": MODAL_CLAP2_LICENSE,
            "elapsed_sec": elapsed_sec,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_modal_clap2_embeddings(
    *,
    b2_audio_keys: Sequence[str] | None = None,
    volume_audio_paths: Sequence[str] | None = None,
    audio_paths: Sequence[Path] | None = None,
    b2_config: Mapping[str, str] | None = None,
    cache_dir: Path | None = None,
    volume: Any = None,
    s3_client: Any = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Extract a pooled unit-normalized CLAP2-L embedding centroid across reference/winner files."""
    from packages.workers.clap2_scorer import extract_clap2_pooled_embeddings

    total_start = time.monotonic()
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    if volume is not None and hasattr(volume, "reload") and callable(volume.reload):
        with contextlib.suppress(Exception):
            volume.reload()

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-embed-worker-"))
    try:
        local_paths: list[Path] = []
        if audio_paths:
            for p in audio_paths:
                cand_p = Path(p)
                if cand_p.is_file():
                    local_paths.append(cand_p)
        elif volume_audio_paths:
            for raw_p in volume_audio_paths:
                cand_p = Path(str(raw_p))
                if cand_p.is_file():
                    local_paths.append(cand_p)
        elif b2_audio_keys:
            resolved_b2_cfg = _resolve_b2_config_for_worker(b2_config)
            b2_client = B2StagingClient(resolved_b2_cfg, s3_client=s3_client)
            for idx, key in enumerate(b2_audio_keys):
                if not str(key).strip():
                    continue
                dst = tmp_dir / f"ref_{idx}_{Path(str(key)).name or 'audio.wav'}"
                b2_client.download_file(str(key), dst)
                if dst.is_file():
                    local_paths.append(dst)

        if not local_paths:
            raise ValueError("No readable audio inputs supplied for CLAP2 embedding extraction")

        result = extract_clap2_pooled_embeddings(
            local_paths,
            cache_dir=resolved_cache_dir,
            open_clip_module=open_clip_module,
            torch_module=torch_module,
        )
        elapsed_sec = round(time.monotonic() - total_start, 3)
        _log_progress(
            "clap2",
            f"Extracted CLAP2-L pooled centroid (tracks={result.get('track_count')}, "
            f"dim={result.get('embedding_dim')}, source={result.get('source')}) in "
            f"{elapsed_sec:.2f}s.",
        )
        return {
            **result,
            "repo_id": MODAL_CLAP2_REPO,
            "license": MODAL_CLAP2_LICENSE,
            "elapsed_sec": elapsed_sec,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_modal_train_taste_lora(
    *,
    dataset_b2_key: str,
    audio_b2_keys: Sequence[str],
    adapter_name: str = "booly_club_v1",
    base_variant: str = "xl_sft",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 1.5e-4,
    max_steps: int = 120,
    grad_accum: int = 2,
    segment_sec: float = 45.0,
    segments_per_track: int = 3,
    seed: int = 42,
    require_shortlist_provenance: bool = True,
    b2_config: Mapping[str, str] | None = None,
    b2_client: B2StagingClient | None = None,
    cache_dir: Path | None = None,
    volume: Any = None,
    trainer_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Download staged AI-generated Shortlist dataset, train PEFT LoRA on GPU, commit to cache."""
    from packages.workers.lora_trainer import (
        TasteLoRATrainSpec,
        run_acestep_lora_training_on_gpu,
        validate_shortlist_provenance,
    )

    spec = TasteLoRATrainSpec(
        adapter_name=adapter_name,
        base_variant=base_variant,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        max_steps=max_steps,
        grad_accum=grad_accum,
        segment_sec=segment_sec,
        segments_per_track=segments_per_track,
        seed=seed,
        require_shortlist_provenance=require_shortlist_provenance,
    )
    resolved_cache_dir = cache_dir if cache_dir is not None else Path(MODAL_MODELS_CACHE_MOUNT)
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    if volume is not None and hasattr(volume, "reload"):
        with contextlib.suppress(Exception):
            volume.reload()

    if not dataset_b2_key or not str(dataset_b2_key).strip():
        raise ValueError("dataset_b2_key must be provided")
    cleaned_audio_keys = [str(k).strip() for k in audio_b2_keys if str(k).strip()]
    if not cleaned_audio_keys:
        raise ValueError("audio_b2_keys must contain at least one staged segment key")

    staging = (
        b2_client
        if b2_client is not None
        else B2StagingClient(_resolve_b2_config_for_worker(b2_config))
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"modal_train_lora_{spec.adapter_name}_"))
    try:
        audio_dir = tmp_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        dataset_json_path = tmp_dir / "dataset.json"

        _log_progress(
            "lora_train",
            f"Downloading staged dataset '{dataset_b2_key}' and {len(cleaned_audio_keys)} "
            f"segments for adapter='{spec.adapter_name}' (variant={spec.base_variant}).",
        )
        staging.download_file(str(dataset_b2_key), dataset_json_path)

        raw_ds = json.loads(dataset_json_path.read_text(encoding="utf-8"))
        raw_samples = raw_ds if isinstance(raw_ds, list) else raw_ds.get("samples", [])
        # Worker-side defense-in-depth copyright provenance check BEFORE downloading audio
        validated_samples = validate_shortlist_provenance(
            raw_samples,
            require_shortlist_provenance=spec.require_shortlist_provenance,
        )

        downloaded_by_name: dict[str, Path] = {}
        for key in cleaned_audio_keys:
            fname = Path(key).name
            dest = audio_dir / fname
            staging.download_file(key, dest)
            downloaded_by_name[fname] = dest

        # Rewrite dataset.json audio_path fields to absolute local paths in audio_dir
        rewritten_samples: list[dict[str, Any]] = []
        for sample in validated_samples:
            s_copy = dict(sample)
            fname = Path(str(s_copy.get("filename") or s_copy.get("audio_path") or "")).name
            if fname in downloaded_by_name:
                s_copy["audio_path"] = str(downloaded_by_name[fname])
                s_copy["filename"] = fname
                rewritten_samples.append(s_copy)
        if not rewritten_samples:
            raise FileNotFoundError(
                "No staged audio segments matched entries in dataset.json after download."
            )

        if isinstance(raw_ds, Mapping):
            updated_ds = dict(raw_ds)
            updated_ds["samples"] = rewritten_samples
        else:
            updated_ds = {"samples": rewritten_samples}
        dataset_json_path.write_text(json.dumps(updated_ds, indent=2) + "\n", encoding="utf-8")

        run_fn = trainer_fn if trainer_fn is not None else run_acestep_lora_training_on_gpu
        train_result = run_fn(
            spec,
            audio_dir,
            dataset_json_path,
            resolved_cache_dir,
            volume=volume,
            reinit_buffers_fn=_reinitialize_acestep_v15_nonpersistent_buffers,
            log_fn=lambda msg: _log_progress("lora_train", msg),
        )

        inventory = inspect_model_cache_inventory(
            resolved_cache_dir,
            last_warmup_target=f"lora:{spec.adapter_name}",
        )
        inventory["volume_committed"] = True
        return {
            "status": str(train_result.get("status", "completed")),
            "adapter_name": spec.adapter_name,
            "adapter_dir": str(train_result.get("adapter_dir", "")),
            "manifest": dict(train_result.get("manifest") or {}),
            "cache_inventory": inventory,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_DEPLOY_SPEC = build_modal_deploy_spec()
_SURGERY_DEPLOY_SPEC = build_modal_surgery_deploy_spec()


def _build_modal_surgery_image() -> Any:
    """Build isolated Pass 4/5 GPU image (`surgery_image`) with audio-separator[gpu] & HF stack."""
    if modal is None:  # pragma: no cover - CPU/hub environment without `modal`
        return None

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(*MODAL_SURGERY_APT_PACKAGES)
        .pip_install(*MODAL_SURGERY_PIP_PACKAGES)
        .pip_install(
            "audioread",
            "pydub",
            "resampy",
            "librosa",
            "einops",
            "rotary-embedding-torch",
            "ml-collections",
        )
        .run_commands(
            "python -c 'from audio_separator.separator import Separator; print(Separator)'"
        )
        .run_commands(
            "apt-get update && apt-get install -y --no-install-recommends git "
            "&& rm -rf /var/lib/apt/lists/*",
            "pip install --no-deps 'git+https://github.com/archimickey/SubRoformer.git' "
            "&& pip install 'omegaconf>=2.3.0'",
            "python -c 'from audio_separator.separator import Separator; "
            "from subroformer.inference.engine import separate_file; "
            "print(Separator, separate_file)'",
        )
        .run_commands(
            "pip install 'open_clip_torch>=4.2.1'",
            "python -c 'import open_clip; print(open_clip.__version__)'",
        )
        .run_commands(
            "pip install --no-deps "
            f"'git+https://github.com/facebookresearch/stem-fission.git@{MODAL_STEM_FISSION_GIT_REF}'",
            "python -c 'from stem_fission import StemSeparator, load_audio, save_wav; "
            "print(StemSeparator, load_audio, save_wav)'",
        )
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
        .pip_install(*MODAL_NEURAL_PIP_PACKAGES)
        .run_commands(
            "apt-get update && apt-get install -y --no-install-recommends "
            "curl git ca-certificates && rm -rf /var/lib/apt/lists/*",
            "mkdir -p /tmp/acemusic_bin && curl -fsSL "
            "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/"
            f"{MODAL_ACE_MUSIC_FLASH_RELEASE_TAG}/acemusic-linux-x86_64.tar.gz "
            "| tar -xz -C /tmp/acemusic_bin && find /tmp/acemusic_bin -name acemusic -type f "
            "-exec install -m 0755 {} /usr/local/bin/acemusic \\; && rm -rf /tmp/acemusic_bin",
            "pip install 'git+https://github.com/ACE-Music/ACE-Music-V1-Flash.git@"
            f"{MODAL_ACE_MUSIC_FLASH_RELEASE_TAG}' 'compressed-tensors>=0.17'",
            "acemusic --version && python -c 'import acemusic; print(acemusic)'",
        )
        .run_commands(
            "pip install 'diffusers>=0.37.0' 'loguru>=0.7.3' 'einops>=0.8.1' "
            "'vector-quantize-pytorch>=1.27.15' 'toml' 'diskcache' 'numba>=0.60' "
            "'pywavelets>=1.8.0' 'pytorch-wavelets>=1.3.0' 'typer-slim>=0.15'",
            "pip install --no-deps 'git+https://github.com/ACE-Music/ACE-Step-1.5.git'",
            "python -c 'from acestep.handler import AceStepHandler; "
            "from acestep.inference import GenerationParams, GenerationConfig, generate_music; "
            "print(AceStepHandler, generate_music)'",
        )
        .run_commands(
            "apt-get update && apt-get install -y --no-install-recommends "
            "gcc libc6-dev && rm -rf /var/lib/apt/lists/* && gcc --version",
        )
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
    strict_neural: bool = True,
    remix_strength: float = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float = 0.75,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for ACE-Step 1.5 XL Turbo / ACE-Music V1 Flash."""
    try:
        return execute_modal_synthesis(
            synthesis_request,
            b2_source_key=b2_source_key,
            b2_output_key=b2_output_key,
            b2_config=b2_config,
            conditioning=conditioning,
            engine=engine,
            retake_at_sec=retake_at_sec,
            strict_neural=strict_neural,
            remix_strength=remix_strength,
            lora_adapter_name=lora_adapter_name,
            lora_scale=lora_scale,
            cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
            volume=models_volume,
            weight_init_budget_sec=MODAL_NEURAL_INFERENCE_BUDGET_SEC,
        )
    except StrictNeuralExecutionError as exc:
        raise RuntimeError(f"StrictNeuralExecutionError: {exc}") from None


def _separate_stems_roformer_entrypoint(
    b2_source_key: str,
    b2_output_prefix: str,
    separation_mode: str = "four_stem",
    b2_config: dict[str, str] | None = None,
    strict_neural: bool = True,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for BS-RoFormer + HTDemucs FT stem separation."""
    try:
        return execute_modal_stem_separation(
            b2_source_key=b2_source_key,
            b2_output_prefix=b2_output_prefix,
            separation_mode=separation_mode,
            strict_neural=strict_neural,
            b2_config=b2_config,
            cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
            volume=models_volume,
        )
    except StrictNeuralExecutionError as exc:
        raise RuntimeError(f"StrictNeuralExecutionError: {exc}") from None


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


def _warmup_model_weights_entrypoint(
    target: str = "roformer",
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint populating `/models_cache` Volume v2 checkpoints."""
    return execute_modal_warmup_weights(
        target=target,
        hf_token=hf_token,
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
        strict_neural: bool = True,
    ) -> dict[str, Any]:
        return _separate_stems_roformer_entrypoint(
            b2_source_key=b2_source_key,
            b2_output_prefix=b2_output_prefix,
            separation_mode=separation_mode,
            b2_config=b2_config,
            strict_neural=strict_neural,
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


def _apply_stemfx_transfer_entrypoint(
    stem_b2_keys: dict[str, str],
    ref_b2_keys: list[str],
    b2_output_key: str,
    weights: list[float] | None = None,
    target_genre: str = "uk_garage",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for Pass 7 StemFX + MultiAFx per-stem FX transfer."""
    return execute_modal_stemfx_transfer(
        stem_b2_keys=stem_b2_keys,
        ref_b2_keys=ref_b2_keys,
        b2_output_key=b2_output_key,
        weights=weights,
        target_genre=target_genre,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
    )


def _restore_vocal_stem_lavasr_entrypoint(
    b2_vocal_key: str,
    b2_output_key: str,
    stem_role: str = "vocals",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for LavaSR v2 isolated vocal stem restoration."""
    return execute_modal_lavasr_vocal_restore(
        b2_vocal_key=b2_vocal_key,
        b2_output_key=b2_output_key,
        stem_role=stem_role,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
    )


def _transcribe_audio_to_abc_entrypoint(
    b2_source_key: str,
    mode: Literal["full", "melody"] = "full",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for optional SheetSage2 Audio-to-ABC transcription."""
    return execute_modal_transcribe_audio_to_abc(
        b2_source_key=b2_source_key,
        mode=mode,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
    )


def _score_clap2_similarity_entrypoint(
    b2_candidate_key: str,
    b2_anchor_key: str = "",
    text_prompt: str = "",
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for CLAP2-L audio-anchor and text similarity scoring."""
    return execute_modal_clap2_score(
        b2_candidate_key=b2_candidate_key,
        b2_anchor_key=b2_anchor_key,
        text_prompt=text_prompt,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
    )


def _rank_candidates_clap2_entrypoint(
    volume_candidate_paths: list[str] | None = None,
    b2_candidate_keys: list[str] | None = None,
    text_prompt: str = "",
    target_genre: str = "uk_garage",
    crate_centroid: list[float] | None = None,
    kept_centroid: list[float] | None = None,
    killed_centroid: list[float] | None = None,
    b2_config: dict[str, str] | None = None,
    return_embeddings: bool = False,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for batch CLAP2-L + TuneJury B1L (+ LAION 497) ranking."""
    return execute_modal_clap2_batch_rank(
        volume_candidate_paths=volume_candidate_paths,
        b2_candidate_keys=b2_candidate_keys,
        text_prompt=text_prompt,
        target_genre=target_genre,
        crate_centroid=crate_centroid,
        kept_centroid=kept_centroid,
        killed_centroid=killed_centroid,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
        return_embeddings=return_embeddings,
    )


def _extract_clap2_embeddings_entrypoint(
    b2_audio_keys: list[str] | None = None,
    volume_audio_paths: list[str] | None = None,
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for pooled CLAP2-L reference/winner centroid extraction."""
    return execute_modal_clap2_embeddings(
        b2_audio_keys=b2_audio_keys,
        volume_audio_paths=volume_audio_paths,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
    )


def _train_taste_lora_entrypoint(
    dataset_b2_key: str,
    audio_b2_keys: list[str],
    adapter_name: str = "booly_club_v1",
    base_variant: str = "xl_sft",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 1.5e-4,
    max_steps: int = 120,
    grad_accum: int = 2,
    segment_sec: float = 45.0,
    segments_per_track: int = 3,
    seed: int = 42,
    require_shortlist_provenance: bool = True,
    b2_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Global-scope Modal GPU entrypoint for copyright-clean ACE-Step 1.5 Taste LoRA training."""
    return execute_modal_train_taste_lora(
        dataset_b2_key=dataset_b2_key,
        audio_b2_keys=audio_b2_keys,
        adapter_name=adapter_name,
        base_variant=base_variant,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        max_steps=max_steps,
        grad_accum=grad_accum,
        segment_sec=segment_sec,
        segments_per_track=segments_per_track,
        seed=seed,
        require_shortlist_provenance=require_shortlist_provenance,
        b2_config=b2_config,
        cache_dir=Path(MODAL_MODELS_CACHE_MOUNT),
        volume=models_volume,
    )


synthesize_remix: Any
train_taste_lora_modal: Any
separate_stems_roformer: Any
inpaint_stable_audio: Any
warmup_model_weights: Any
apply_stemfx_transfer_modal: Any
restore_vocal_stem_lavasr_modal: Any
transcribe_audio_to_abc: Any
score_clap2_similarity_modal: Any
rank_candidates_clap2_modal: Any
extract_clap2_embeddings_modal: Any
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

    train_taste_lora_modal = app.function(
        name=MODAL_TRAIN_LORA_FUNCTION_NAME,
        image=modal_image,
        gpu=_DEPLOY_SPEC["gpu_preference"],
        scaledown_window=_DEPLOY_SPEC["scaledown_window"],
        max_containers=_DEPLOY_SPEC["max_containers"],
        volumes={_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_DEPLOY_SPEC["timeout"],
        startup_timeout=_DEPLOY_SPEC["startup_timeout"],
    )(_train_taste_lora_entrypoint)
else:  # pragma: no cover - CPU/hub fallback when `modal` SDK is absent
    synthesize_remix = _synthesize_remix_entrypoint
    train_taste_lora_modal = _train_taste_lora_entrypoint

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

    warmup_model_weights = app.function(
        name=MODAL_WARMUP_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_warmup_model_weights_entrypoint)

    apply_stemfx_transfer_modal = app.function(
        name=MODAL_STEMFX_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_apply_stemfx_transfer_entrypoint)

    restore_vocal_stem_lavasr_modal = app.function(
        name=MODAL_LAVASR_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_restore_vocal_stem_lavasr_entrypoint)

    transcribe_audio_to_abc = app.function(
        name=MODAL_SHEETSAGE2_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_transcribe_audio_to_abc_entrypoint)

    score_clap2_similarity_modal = app.function(
        name=MODAL_CLAP2_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_score_clap2_similarity_entrypoint)

    rank_candidates_clap2_modal = app.function(
        name=MODAL_CLAP2_BATCH_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_rank_candidates_clap2_entrypoint)

    extract_clap2_embeddings_modal = app.function(
        name=MODAL_CLAP2_EMBED_FUNCTION_NAME,
        image=surgery_image,
        gpu=_SURGERY_DEPLOY_SPEC["gpu"],
        scaledown_window=_SURGERY_DEPLOY_SPEC["scaledown_window"],
        max_containers=_SURGERY_DEPLOY_SPEC["max_containers"],
        volumes={_SURGERY_DEPLOY_SPEC["volume_mount"]: models_volume},
        timeout=_SURGERY_DEPLOY_SPEC["timeout"],
        startup_timeout=_SURGERY_DEPLOY_SPEC["startup_timeout"],
    )(_extract_clap2_embeddings_entrypoint)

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
            strict_neural: bool = True,
        ) -> dict[str, Any]:
            return self.run_separate_stems(
                b2_source_key=b2_source_key,
                b2_output_prefix=b2_output_prefix,
                separation_mode=separation_mode,
                b2_config=b2_config,
                strict_neural=strict_neural,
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
    warmup_model_weights = _warmup_model_weights_entrypoint
    apply_stemfx_transfer_modal = _apply_stemfx_transfer_entrypoint
    restore_vocal_stem_lavasr_modal = _restore_vocal_stem_lavasr_entrypoint
    transcribe_audio_to_abc = _transcribe_audio_to_abc_entrypoint
    score_clap2_similarity_modal = _score_clap2_similarity_entrypoint
    rank_candidates_clap2_modal = _rank_candidates_clap2_entrypoint
    extract_clap2_embeddings_modal = _extract_clap2_embeddings_entrypoint
    AudioSurgeryWorker = _AudioSurgerySnapshotWorkerImpl


def run_remote_warmup_cli(
    target: str,
    *,
    output_path: Path = Path("docs/model_cache_status.json"),
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Invoke deployed `audio-swarm-synth.warmup_model_weights` and persist JSON inventory."""
    if modal is None:
        raise RuntimeError("modal SDK is required to invoke remote warmup_model_weights")
    remote_fn = modal.Function.from_name(MODAL_APP_NAME, MODAL_WARMUP_FUNCTION_NAME)
    result: dict[str, Any] = dict(
        remote_fn.remote(
            target=target,
            hf_token=(hf_token or os.environ.get("HF_TOKEN") or "").strip() or None,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `.github/workflows/warmup_modal_weights.yml`."""
    parser = argparse.ArgumentParser(description="Audio-swarm Modal GPU Worker CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    warmup_p = sub.add_parser("warmup", help="Warm up neural model weights on Modal /models_cache")
    warmup_p.add_argument(
        "--target",
        default="roformer",
        choices=list(MODAL_WARMUP_TARGETS),
    )
    warmup_p.add_argument("--output-path", default="docs/model_cache_status.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "warmup":
        inventory = run_remote_warmup_cli(
            target=str(args.target),
            output_path=Path(str(args.output_path)),
        )
        print(
            f"Warmed up Modal weights target={args.target}: "
            f"total_size_gb={inventory.get('total_size_gb', 0.0)}"
        )
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
