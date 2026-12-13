"""Deterministic offline unit tests for `packages/orchestrator/router.py` and `runner.py`."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from packages.contracts import JobTicket, TrackManifest
from packages.orchestrator import (
    BudgetPolicyViolationError,
    ComputeQuotaState,
    ZeroDollarComputeRouter,
    apply_route_to_ticket,
    load_compute_router_policy,
    run_orchestrated_job,
)


def test_router_loads_compute_policy_and_rejects_nonzero_spend_cap(tmp_path: Path) -> None:
    policy = load_compute_router_policy()
    assert policy.policy_version == "2026.12"
    assert policy.monthly_hard_spend_cap_usd == 0.0
    assert policy.modal_soft_cap_usd == 28.0
    assert policy.colab_headless_automation is False

    bad_policy = tmp_path / "bad_policy.yaml"
    bad_policy.write_text("monthly_hard_spend_cap_usd: 10.00\n", encoding="utf-8")
    with pytest.raises(BudgetPolicyViolationError, match=r"0\.00"):
        load_compute_router_policy(bad_policy)


def test_router_priority_failover_chain_modal_kaggle_zerogpu_colab() -> None:
    router = ZeroDollarComputeRouter()

    # 1. Modal L4 primary
    d_l4 = router.route("drop_preview_16bar", ComputeQuotaState(modal_spend_usd=5.0))
    assert d_l4.compute_tier == "modal_l4"
    assert d_l4.estimated_cost_usd == 0.0

    # 2. Modal A10G fallback when L4 unavailable
    d_a10g = router.route(
        "full_render",
        ComputeQuotaState(modal_spend_usd=5.0, modal_l4_available=False, modal_a10g_available=True),
    )
    assert d_a10g.compute_tier == "modal_a10g"

    # 3. Kaggle T4x2 overflow when Modal reaches $28 soft cap or max concurrency (2)
    d_kaggle_spend = router.route(
        "full_render",
        ComputeQuotaState(modal_spend_usd=28.0, kaggle_remaining_weekly_hours=10.0),
    )
    assert d_kaggle_spend.compute_tier == "kaggle_t4x2"

    d_kaggle_conc = router.route(
        "drop_preview_16bar",
        ComputeQuotaState(modal_active_jobs=2, kaggle_remaining_weekly_hours=2.0),
    )
    assert d_kaggle_conc.compute_tier == "kaggle_t4x2"

    # Preferred batch workloads go directly to Kaggle T4x2
    d_lokr = router.route("lokr_training", ComputeQuotaState(modal_spend_usd=0.0))
    assert d_lokr.compute_tier == "kaggle_t4x2"

    # 4. HF ZeroGPU ONLY for drop_preview_16bar when Modal & Kaggle exhausted
    exhausted_modal_kaggle = ComputeQuotaState(
        modal_spend_usd=28.5,
        kaggle_remaining_weekly_hours=0.5,
        hf_remaining_daily_minutes=3.5,
    )
    d_hf = router.route("drop_preview_16bar", exhausted_modal_kaggle)
    assert d_hf.compute_tier == "hf_zerogpu"
    assert d_hf.estimated_cost_usd == 0.0

    # Full render skips HF ZeroGPU and falls back to Manual Colab
    d_colab_full = router.route("full_render", exhausted_modal_kaggle)
    assert d_colab_full.compute_tier == "manual_colab"
    assert d_colab_full.ticket_status == "pending_manual_colab"
    assert d_colab_full.headless_automation is False

    # 5. Drop preview also falls back to Manual Colab once HF ZeroGPU minutes hit 0
    d_colab_drop = router.route(
        "drop_preview_16bar",
        ComputeQuotaState(
            modal_spend_usd=29.0,
            kaggle_remaining_weekly_hours=0.2,
            hf_remaining_daily_minutes=0.0,
        ),
    )
    assert d_colab_drop.compute_tier == "manual_colab"
    assert d_colab_drop.ticket_status == "pending_manual_colab"
    assert d_colab_drop.headless_automation is False


def test_apply_route_and_orchestrated_manual_colab_summary(tmp_path: Path) -> None:
    router = ZeroDollarComputeRouter()
    track_id = uuid4()
    manifest = TrackManifest(
        track_id=track_id,
        source_drive_file_id="drive-file-55",
        source_sha256="c" * 64,
        original_filename="bassline_vip.wav",
        staging_b2_key="staging/bassline_vip.wav",
        duration_sec=195.0,
        rights_attestation_confirmed=True,
        target_genre="bassline",
    )

    base_ticket = JobTicket(
        job_id=uuid4(),
        track_id=track_id,
        status="queued",
        compute_tier="modal_l4",
    )
    colab_decision = router.route(
        "full_render",
        ComputeQuotaState(
            modal_spend_usd=28.5,
            kaggle_remaining_weekly_hours=0.0,
            hf_remaining_daily_minutes=0.0,
        ),
    )
    updated = apply_route_to_ticket(base_ticket, colab_decision)
    assert updated.status == "pending_manual_colab"
    assert updated.compute_tier == "manual_colab"
    assert updated.estimated_cost_usd == 0.0

    summary_file = tmp_path / "SUMMARY.md"
    run_res = run_orchestrated_job(
        manifest=manifest,
        workload="full_render",
        quota=ComputeQuotaState(
            modal_spend_usd=28.5,
            kaggle_remaining_weekly_hours=0.0,
            hf_remaining_daily_minutes=0.0,
        ),
        summary_path=summary_file,
        colab_output_dir=tmp_path / "colab",
    )
    assert run_res.ticket.status == "pending_manual_colab"
    assert run_res.colab_notebook_path is not None
    assert run_res.colab_notebook_path.is_file()
    assert summary_file.is_file()
    summary_text = summary_file.read_text(encoding="utf-8")
    assert "pending_manual_colab" in summary_text
    assert "bassline_vip.wav" in summary_text
