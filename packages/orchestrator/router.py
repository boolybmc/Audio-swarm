"""$0/month Compute Router (Modal -> Kaggle CLI -> HF ZeroGPU -> Manual Colab)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]

from packages.contracts import ComputeTier, JobStatus, JobTicket

DEFAULT_COMPUTE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "compute_policy.yaml"

WorkloadType = Literal[
    "drop_preview_16bar",
    "full_render",
    "lokr_training",
    "batch_remix",
    "modal_overflow",
]


class BudgetPolicyViolationError(ValueError):
    """Raised when `compute_policy.yaml` attempts to raise the $0.00 monthly hard spend cap."""


@dataclass(frozen=True)
class ComputeRouterPolicy:
    """Loaded $0/month free-tier compute policy from `config/compute_policy.yaml`."""

    policy_version: str = "2026.12"
    monthly_hard_spend_cap_usd: float = 0.00
    modal_enabled: bool = True
    modal_soft_cap_usd: float = 28.00
    modal_max_concurrent_jobs: int = 2
    kaggle_enabled: bool = True
    kaggle_min_remaining_weekly_hours: float = 1.0
    kaggle_preferred_workloads: tuple[str, ...] = (
        "lokr_training",
        "batch_remix",
        "modal_overflow",
    )
    hf_enabled: bool = True
    hf_daily_free_minutes: float = 5.0
    hf_preferred_workloads: tuple[str, ...] = ("drop_preview_16bar",)
    colab_enabled: bool = True
    colab_headless_automation: bool = False


@dataclass(frozen=True)
class ComputeQuotaState:
    """Live free-tier quota and concurrency snapshot used by `ZeroDollarComputeRouter`."""

    modal_spend_usd: float = 0.0
    modal_active_jobs: int = 0
    modal_l4_available: bool = True
    modal_a10g_available: bool = True
    kaggle_remaining_weekly_hours: float = 30.0
    hf_remaining_daily_minutes: float = 5.0


@dataclass(frozen=True)
class RouteDecision:
    """Deterministic routing outcome from `ZeroDollarComputeRouter`."""

    compute_tier: ComputeTier
    ticket_status: JobStatus
    estimated_cost_usd: float
    headless_automation: bool
    reason: str


def load_compute_router_policy(policy_path: Path | None = None) -> ComputeRouterPolicy:
    """Load and validate `config/compute_policy.yaml`, enforcing a strict $0.00 spend cap."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}

    hard_cap = float(raw.get("monthly_hard_spend_cap_usd", 0.0))
    if hard_cap > 0.0:
        raise BudgetPolicyViolationError(
            f"monthly_hard_spend_cap_usd must remain 0.00; got ${hard_cap:.2f}"
        )

    providers = raw.get("providers", {})
    modal = providers.get("modal_starter", {})
    kaggle = providers.get("kaggle_cli_batch", {})
    hf = providers.get("hf_zerogpu", {})
    colab = providers.get("manual_colab_burst", {})

    if bool(colab.get("headless_automation", False)):
        raise BudgetPolicyViolationError("manual_colab_burst.headless_automation must remain False")

    return ComputeRouterPolicy(
        policy_version=str(raw.get("policy_version", "2026.12")),
        monthly_hard_spend_cap_usd=0.0,
        modal_enabled=bool(modal.get("enabled", True)),
        modal_soft_cap_usd=float(modal.get("soft_cap_usd", 28.0)),
        modal_max_concurrent_jobs=int(modal.get("max_concurrent_jobs", 2)),
        kaggle_enabled=bool(kaggle.get("enabled", True)),
        kaggle_min_remaining_weekly_hours=float(kaggle.get("min_remaining_weekly_hours", 1.0)),
        kaggle_preferred_workloads=tuple(
            str(w)
            for w in kaggle.get(
                "preferred_workloads", ["lokr_training", "batch_remix", "modal_overflow"]
            )
        ),
        hf_enabled=bool(hf.get("enabled", True)),
        hf_daily_free_minutes=float(hf.get("daily_free_minutes", 5.0)),
        hf_preferred_workloads=tuple(
            str(w) for w in hf.get("preferred_workloads", ["drop_preview_16bar"])
        ),
        colab_enabled=bool(colab.get("enabled", True)),
        colab_headless_automation=False,
    )


class ZeroDollarComputeRouter:
    """Routes GPU workloads strictly within $0/month free tiers."""

    def __init__(
        self,
        *,
        policy: ComputeRouterPolicy | None = None,
        policy_path: Path | None = None,
    ) -> None:
        self._policy = policy if policy is not None else load_compute_router_policy(policy_path)
        if self._policy.monthly_hard_spend_cap_usd > 0.0:
            raise BudgetPolicyViolationError("monthly_hard_spend_cap_usd must be 0.00")

    @property
    def policy(self) -> ComputeRouterPolicy:
        return self._policy

    def route(
        self,
        workload: WorkloadType,
        quota: ComputeQuotaState | None = None,
    ) -> RouteDecision:
        """Select the optimal $0 compute tier for `workload` given live `quota`."""
        q = quota if quota is not None else ComputeQuotaState()
        p = self._policy

        kaggle_ready = (
            p.kaggle_enabled
            and q.kaggle_remaining_weekly_hours >= p.kaggle_min_remaining_weekly_hours
        )

        # Dedicated batch/training workloads go straight to Kaggle T4x2 when weekly quota allows
        if workload in ("lokr_training", "batch_remix") and kaggle_ready:
            return RouteDecision(
                compute_tier="kaggle_t4x2",
                ticket_status="queued",
                estimated_cost_usd=0.0,
                headless_automation=True,
                reason=(
                    f"Routed preferred batch workload '{workload}' to Kaggle T4x2 "
                    f"({q.kaggle_remaining_weekly_hours:.1f}h weekly quota remaining)."
                ),
            )

        # Priority 1: Modal Starter ($30 free credit, $28 soft cap, max 2 concurrent)
        modal_ready = (
            p.modal_enabled
            and q.modal_spend_usd < p.modal_soft_cap_usd
            and q.modal_active_jobs < p.modal_max_concurrent_jobs
        )
        if modal_ready:
            if q.modal_l4_available:
                return RouteDecision(
                    compute_tier="modal_l4",
                    ticket_status="queued",
                    estimated_cost_usd=0.0,
                    headless_automation=True,
                    reason=(
                        f"Selected Modal Starter L4 (spend ${q.modal_spend_usd:.2f}/"
                        f"${p.modal_soft_cap_usd:.2f}, active {q.modal_active_jobs}/"
                        f"{p.modal_max_concurrent_jobs})."
                    ),
                )
            if q.modal_a10g_available:
                return RouteDecision(
                    compute_tier="modal_a10g",
                    ticket_status="queued",
                    estimated_cost_usd=0.0,
                    headless_automation=True,
                    reason=(
                        f"Selected Modal Starter A10G fallback (L4 unavailable; spend "
                        f"${q.modal_spend_usd:.2f}/${p.modal_soft_cap_usd:.2f})."
                    ),
                )

        # Priority 2: Kaggle CLI batch overflow (NvidiaTeslaT4)
        if kaggle_ready:
            return RouteDecision(
                compute_tier="kaggle_t4x2",
                ticket_status="queued",
                estimated_cost_usd=0.0,
                headless_automation=True,
                reason=(
                    f"Modal capacity/soft cap reached; failed over '{workload}' to Kaggle T4x2 "
                    f"({q.kaggle_remaining_weekly_hours:.1f}h remaining)."
                ),
            )

        # Priority 3: HF ZeroGPU ONLY for 16-bar drop previews
        if (
            p.hf_enabled
            and workload in p.hf_preferred_workloads
            and q.hf_remaining_daily_minutes > 0.0
        ):
            return RouteDecision(
                compute_tier="hf_zerogpu",
                ticket_status="queued",
                estimated_cost_usd=0.0,
                headless_automation=True,
                reason=(
                    f"Routed '{workload}' to HF ZeroGPU "
                    f"({q.hf_remaining_daily_minutes:.2f}m daily free quota remaining)."
                ),
            )

        # Priority 4: Manual Colab burst fallback (strictly zero headless automation)
        return RouteDecision(
            compute_tier="manual_colab",
            ticket_status="pending_manual_colab",
            estimated_cost_usd=0.0,
            headless_automation=False,
            reason=(
                "Automated $0 tiers exhausted or ineligible; queued Manual Colab burst "
                "(headless_automation=False)."
            ),
        )


def apply_route_to_ticket(ticket: JobTicket, decision: RouteDecision) -> JobTicket:
    """Return an updated `JobTicket` reflecting a `RouteDecision` at $0.00 cost."""
    return ticket.model_copy(
        update={
            "compute_tier": decision.compute_tier,
            "status": decision.ticket_status,
            "estimated_cost_usd": 0.0,
        }
    )
