"""Thin client for Hugging Face ZeroGPU Space (`drop_preview_16bar`, 5.0 min/day cap)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml  # type: ignore[import-untyped]

from packages.contracts import SynthesisRequest


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Resolve `config/<filename>` by walking ancestors without fixed `parents[N]` indexing."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        if candidate.is_file():
            return candidate
    return Path("/root/config") / filename


DEFAULT_COMPUTE_POLICY_PATH = _resolve_config_path("compute_policy.yaml")


class ZeroGPUPolicyViolationError(ValueError):
    """Raised when a ZeroGPU call exceeds daily free minutes or targets an unsupported stage."""


@dataclass(frozen=True)
class HFZeroGPUPolicy:
    """HF ZeroGPU policy loaded from `config/compute_policy.yaml`."""

    enabled: bool = True
    daily_free_minutes: float = 5.0
    preferred_workloads: tuple[str, ...] = ("drop_preview_16bar",)


def load_hf_zerogpu_policy(policy_path: Path | None = None) -> HFZeroGPUPolicy:
    """Load `providers.hf_zerogpu` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    if policy_path is None and not resolved.is_file():
        return HFZeroGPUPolicy()
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    cfg = raw.get("providers", {}).get("hf_zerogpu", {})
    workloads = tuple(str(w) for w in cfg.get("preferred_workloads", ["drop_preview_16bar"]))
    return HFZeroGPUPolicy(
        enabled=bool(cfg.get("enabled", True)),
        daily_free_minutes=float(cfg.get("daily_free_minutes", 5.0)),
        preferred_workloads=workloads,
    )


class HFZeroGPUClient:
    """Thin HTTP client for HF ZeroGPU Space limited to 16-bar drop previews."""

    def __init__(
        self,
        space_url: str,
        *,
        hf_token: str | None = None,
        used_daily_minutes: float = 0.0,
        http_client: httpx.Client | None = None,
        policy_path: Path | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        if not space_url.strip():
            raise ValueError("space_url must be non-empty")
        self._space_url = space_url.rstrip("/")
        self._hf_token = hf_token
        self._policy = load_hf_zerogpu_policy(policy_path)
        self._used_daily_minutes = max(0.0, float(used_daily_minutes))
        self._owns_client = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(timeout=timeout_sec)

    @property
    def policy(self) -> HFZeroGPUPolicy:
        return self._policy

    @property
    def used_daily_minutes(self) -> float:
        return self._used_daily_minutes

    @property
    def remaining_minutes(self) -> float:
        return max(0.0, round(self._policy.daily_free_minutes - self._used_daily_minutes, 4))

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def run_drop_preview(
        self,
        request: SynthesisRequest,
        *,
        text_prompt: str,
        estimated_minutes: float = 0.5,
    ) -> dict[str, Any]:
        """Dispatch a `drop_preview_16bar` render to HF ZeroGPU within the 5.0 min/day cap."""
        if not self._policy.enabled:
            raise ZeroGPUPolicyViolationError("HF ZeroGPU provider is disabled")
        if request.stage not in self._policy.preferred_workloads:
            raise ZeroGPUPolicyViolationError(
                f"HF ZeroGPU only supports {self._policy.preferred_workloads}, "
                f"got stage '{request.stage}'"
            )
        if estimated_minutes <= 0.0:
            raise ValueError("estimated_minutes must be positive")
        if self._used_daily_minutes + estimated_minutes > self._policy.daily_free_minutes:
            raise ZeroGPUPolicyViolationError(
                f"HF ZeroGPU daily budget exceeded: used {self._used_daily_minutes:.2f}m + "
                f"requested {estimated_minutes:.2f}m > {self._policy.daily_free_minutes:.2f}m"
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._hf_token:
            headers["Authorization"] = f"Bearer {self._hf_token}"

        payload = {
            "engine": request.engine,
            "mode": request.mode,
            "stage": request.stage,
            "cover_strength": request.cover_strength,
            "duration_sec": request.duration_sec,
            "prompt": text_prompt,
        }
        response = self._http.post(
            f"{self._space_url}/api/predict",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        self._used_daily_minutes = round(self._used_daily_minutes + estimated_minutes, 4)
        result: dict[str, Any] = response.json()
        return result
