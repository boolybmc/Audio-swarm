"""Kaggle CLI batch worker builder (`NvidiaTeslaT4`, <=7200s, zero SSH/tunnels)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Resolve `config/<filename>` by walking ancestors without fixed `parents[N]` indexing."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        if candidate.is_file():
            return candidate
    return Path("/root/config") / filename


DEFAULT_COMPUTE_POLICY_PATH = _resolve_config_path("compute_policy.yaml")


class KagglePolicyViolationError(ValueError):
    """Raised when a Kaggle batch job violates `compute_policy.yaml` guardrails."""


@dataclass(frozen=True)
class KaggleBatchPolicy:
    """Kaggle CLI batch policy loaded from `config/compute_policy.yaml`."""

    enabled: bool = True
    accelerator: str = "NvidiaTeslaT4"
    min_remaining_weekly_hours: float = 1.0
    max_session_seconds: int = 7200
    preferred_workloads: tuple[str, ...] = ("lokr_training", "batch_remix", "modal_overflow")
    allow_ssh_or_tunnels: bool = False


@dataclass(frozen=True)
class KaggleBatchSpec:
    """Parameters for building a Kaggle CLI batch script and `kernel-metadata.json`."""

    kernel_slug: str
    title: str
    code_file: str = "run_batch.py"
    accelerator: str = "NvidiaTeslaT4"
    session_seconds: int = 3600
    remaining_weekly_hours: float = 10.0
    enable_ssh_or_tunnels: bool = False
    enable_internet: bool = True
    is_private: bool = True


def load_kaggle_policy(policy_path: Path | None = None) -> KaggleBatchPolicy:
    """Load `providers.kaggle_cli_batch` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    if policy_path is None and not resolved.is_file():
        return KaggleBatchPolicy()
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    cfg = raw.get("providers", {}).get("kaggle_cli_batch", {})
    workloads = tuple(
        str(w) for w in cfg.get("preferred_workloads", ["lokr_training", "batch_remix"])
    )
    return KaggleBatchPolicy(
        enabled=bool(cfg.get("enabled", True)),
        accelerator=str(cfg.get("accelerator", "NvidiaTeslaT4")),
        min_remaining_weekly_hours=float(cfg.get("min_remaining_weekly_hours", 1.0)),
        max_session_seconds=int(cfg.get("max_session_seconds", 7200)),
        preferred_workloads=workloads,
        allow_ssh_or_tunnels=bool(cfg.get("allow_ssh_or_tunnels", False)),
    )


def validate_kaggle_spec(
    spec: KaggleBatchSpec,
    *,
    policy_path: Path | None = None,
) -> KaggleBatchSpec:
    """Enforce Kaggle accelerator, session duration, weekly quota, and anti-SSH rules."""
    policy = load_kaggle_policy(policy_path)
    if not policy.enabled:
        raise KagglePolicyViolationError("Kaggle CLI batch provider is disabled")
    if "/" not in spec.kernel_slug or not spec.kernel_slug.strip():
        raise KagglePolicyViolationError(
            "kernel_slug must be formatted as '<username>/<kernel-name>'"
        )
    if spec.accelerator != policy.accelerator:
        raise KagglePolicyViolationError(
            f"Accelerator '{spec.accelerator}' rejected; policy requires '{policy.accelerator}'"
        )
    if spec.session_seconds <= 0 or spec.session_seconds > policy.max_session_seconds:
        raise KagglePolicyViolationError(
            f"session_seconds ({spec.session_seconds}) exceeds cap {policy.max_session_seconds}"
        )
    if spec.remaining_weekly_hours < policy.min_remaining_weekly_hours:
        raise KagglePolicyViolationError(
            f"remaining_weekly_hours ({spec.remaining_weekly_hours:.2f}h) below minimum "
            f"{policy.min_remaining_weekly_hours:.2f}h"
        )
    if spec.enable_ssh_or_tunnels and not policy.allow_ssh_or_tunnels:
        raise KagglePolicyViolationError("SSH and tunnels are strictly forbidden on Kaggle workers")
    return spec


def build_kernel_metadata(
    spec: KaggleBatchSpec,
    *,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Build a policy-compliant Kaggle CLI `kernel-metadata.json` dictionary."""
    validated = validate_kaggle_spec(spec, policy_path=policy_path)
    return {
        "id": validated.kernel_slug,
        "title": validated.title,
        "code_file": validated.code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": str(validated.is_private).lower(),
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": str(validated.enable_internet).lower(),
        "machine_shape": validated.accelerator,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def write_kaggle_bundle(
    spec: KaggleBatchSpec,
    bundle_dir: Path,
    *,
    job_payload: Mapping[str, Any],
    policy_path: Path | None = None,
) -> Path:
    """Write `kernel-metadata.json` and batch runner script into `bundle_dir`."""
    metadata = build_kernel_metadata(spec, policy_path=policy_path)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = bundle_dir / "kernel-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    payload_json = json.dumps(dict(job_payload), indent=2)
    script_body = (
        '"""Auto-generated Audio-swarm Kaggle T4x2 batch script (zero SSH/tunnels)."""\n'
        "import json\n"
        f"JOB_PAYLOAD = json.loads({payload_json!r})\n"
        "def main() -> None:\n"
        '    print("Starting Audio-swarm Kaggle batch job:", JOB_PAYLOAD.get("job_id"))\n'
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    (bundle_dir / spec.code_file).write_text(script_body, encoding="utf-8")
    return metadata_path
