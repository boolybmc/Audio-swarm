"""Modal Starter ($30/mo free credit, $28 soft cap) serverless GPU worker config & guardrails.

Safe to import in CPU/hub environments without `modal` or `torch` installed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

DEFAULT_COMPUTE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "compute_policy.yaml"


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
    volume_v2_cache_mount: str = "/models_cache"
    max_concurrent_jobs: int = 2


@dataclass(frozen=True)
class ModalWorkerConfig:
    """Deployment specification for the Audio-swarm Modal serverless GPU worker."""

    app_name: str = "audio-swarm-gpu"
    gpu: str = "L4"
    scaledown_window_sec: int = 15
    volume_v2_cache_mount: str = "/models_cache"
    max_concurrent_jobs: int = 2
    monthly_spend_usd: float = 0.0
    region: str | None = None
    shared_endpoint: bool = False
    use_sandbox: bool = False


def load_modal_policy(policy_path: Path | None = None) -> ModalStarterPolicy:
    """Load `providers.modal_starter` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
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
        volume_v2_cache_mount=str(cfg.get("volume_v2_cache_mount", "/models_cache")),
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
    """Return validated kwargs for `@app.function(...)` without importing `modal`."""
    policy = load_modal_policy(policy_path)
    cfg = config if config is not None else ModalWorkerConfig(gpu=policy.default_gpu)
    if use_fallback_gpu:
        cfg = ModalWorkerConfig(
            app_name=cfg.app_name,
            gpu=policy.fallback_gpu,
            scaledown_window_sec=cfg.scaledown_window_sec,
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
        "volumes": {validated.volume_v2_cache_mount: "audio-swarm-models-v2"},
    }
