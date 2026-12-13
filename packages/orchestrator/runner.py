"""End-to-end orchestrator entrypoint wiring router, Hive Mind, Drive BYOS, and LangGraph."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from packages.agents import SwarmDependencies, run_swarm_pipeline
from packages.contracts import (
    CriticVerdict,
    DSPAnalysisReport,
    JobTicket,
    TargetGenre,
    TrackManifest,
)
from packages.hive_mind import HiveMindStore
from packages.mcp_gdrive_byos import GDriveBYOSMCPServer, ScratchWorkspace
from packages.orchestrator.router import (
    ComputeQuotaState,
    RouteDecision,
    WorkloadType,
    ZeroDollarComputeRouter,
    apply_route_to_ticket,
)
from packages.workers import build_manual_colab_bundle


@dataclass(frozen=True)
class OrchestratorRunResult:
    """Complete result from an orchestrated cloud audio swarm run."""

    ticket: JobTicket
    route_decision: RouteDecision
    summary_markdown: str
    summary_path: Path | None = None
    verdict: CriticVerdict | None = None
    colab_notebook_path: Path | None = None


def render_summary_markdown(
    ticket: JobTicket,
    *,
    manifest: TrackManifest | None = None,
    verdict: CriticVerdict | None = None,
    dsp_report: DSPAnalysisReport | None = None,
    route_decision: RouteDecision | None = None,
    timestamp_utc: str | None = None,
) -> str:
    """Render deterministic mobile-friendly Markdown for `SUMMARY.md`."""
    ts = timestamp_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# SUMMARY.md — Audio-swarm Latest Job Status",
        "",
        f"- **Updated (UTC):** `{ts}`",
        f"- **Job ID:** `{ticket.job_id}`",
        f"- **Track ID:** `{ticket.track_id}`",
        f"- **Status:** `{ticket.status}`",
        f"- **Compute Tier:** `{ticket.compute_tier}`",
        f"- **Retries:** `{ticket.retry_count}`",
        f"- **Estimated Spend:** `${ticket.estimated_cost_usd:.2f}` ($0/month guardrail)",
    ]

    if route_decision is not None:
        lines.append(f"- **Routing Reason:** {route_decision.reason}")

    if manifest is not None:
        lines.extend(
            [
                "",
                "## Track Manifest",
                f"- **Filename:** `{manifest.original_filename}`",
                f"- **Target Genre:** `{manifest.target_genre}`",
                f"- **Rights Attestation Confirmed:** `{manifest.rights_attestation_confirmed}`",
                f"- **Private / Unreleased:** `{manifest.is_private_unreleased}`",
            ]
        )

    if dsp_report is not None:
        lines.extend(
            [
                "",
                "## DSP Physics",
                f"- **BPM / Key:** `{dsp_report.bpm:.2f} BPM` / `{dsp_report.key_camelot}` "
                f"(`{dsp_report.key_musical}`)",
                f"- **Swing Ratio:** `{dsp_report.swing_ratio_pct:.1f}%`",
                f"- **Sub Mono Correlation (<120 Hz):** "
                f"`{dsp_report.sub_mono_correlation_120hz:.4f}`",
                f"- **Integrated LUFS:** `{dsp_report.integrated_lufs:.2f} LUFS`",
                f"- **True Peak:** `{dsp_report.true_peak_dbtp:.2f} dBTP`",
                f"- **Crest Factor:** `{dsp_report.crest_factor_db:.2f} dB`",
            ]
        )

    if verdict is not None:
        lines.extend(
            [
                "",
                "## Calibrated 3-Gate Critic",
                f"- **Accepted:** `{verdict.accepted}`",
                f"- **DSP Hard Pass:** `{verdict.dsp_hard_pass}`",
                f"- **CLAP2 Anchor / Text Sim:** `{verdict.clap2_anchor_sim:.4f}` / "
                f"`{verdict.clap2_text_sim:.4f}`",
                f"- **Gemini Structure Score:** `{verdict.gemini_structure_score}`",
                f"- **Composite Score:** `{verdict.composite_score:.4f}`",
                f"- **Feedback:** {verdict.actionable_feedback}",
            ]
        )

    lines.extend(["", "## Output Artifacts"])
    if ticket.output_artifacts:
        for key, value in sorted(ticket.output_artifacts.items()):
            lines.append(f"- **{key}:** `{value}`")
    else:
        lines.append("- _None yet_")

    lines.append("")
    return "\n".join(lines)


def write_summary_markdown(summary_path: Path, content: str) -> Path:
    """Persist rendered Markdown status to `SUMMARY.md`."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(content, encoding="utf-8")
    return summary_path


def run_orchestrated_job(
    *,
    manifest: TrackManifest,
    source_audio_path: Path | None = None,
    workload: WorkloadType = "drop_preview_16bar",
    quota: ComputeQuotaState | None = None,
    router: ZeroDollarComputeRouter | None = None,
    swarm_deps: SwarmDependencies | None = None,
    hive_mind_store: HiveMindStore | None = None,
    gdrive_server: GDriveBYOSMCPServer | None = None,
    summary_path: Path | None = None,
    colab_output_dir: Path | None = None,
    lease_owner: str = "github-actions-orchestrator",
    job_id: UUID | None = None,
) -> OrchestratorRunResult:
    """Route a track job via $0 Compute Router, execute swarm or Manual Colab, and write summary."""
    verified_manifest = TrackManifest.model_validate(manifest)
    resolved_router = router if router is not None else ZeroDollarComputeRouter()
    decision = resolved_router.route(workload, quota)

    initial_ticket = JobTicket(
        job_id=job_id or uuid4(),
        track_id=verified_manifest.track_id,
        status=decision.ticket_status,
        compute_tier=decision.compute_tier,
        estimated_cost_usd=0.0,
    )
    ticket = apply_route_to_ticket(initial_ticket, decision)

    lease_acquired = False
    if hive_mind_store is not None:
        ticket = hive_mind_store.upsert_job_ticket(ticket)
        leased = hive_mind_store.acquire_lease(ticket.job_id, lease_owner, ttl_seconds=600)
        if leased is not None:
            ticket = leased
            lease_acquired = True

    verdict: CriticVerdict | None = None
    dsp_report: DSPAnalysisReport | None = None
    colab_notebook_path: Path | None = None

    try:
        if decision.compute_tier == "manual_colab":
            out_dir = colab_output_dir if colab_output_dir is not None else Path("colab_bundles")
            bundle = build_manual_colab_bundle(ticket, verified_manifest, out_dir)
            ticket = bundle.updated_ticket.model_copy(
                update={
                    "output_artifacts": {
                        **bundle.updated_ticket.output_artifacts,
                        "colab_notebook": str(bundle.notebook_path),
                    }
                }
            )
            colab_notebook_path = bundle.notebook_path
        elif swarm_deps is not None and source_audio_path is not None:
            with ScratchWorkspace(ticket.job_id) as ws:
                final_state = run_swarm_pipeline(
                    manifest=verified_manifest,
                    ticket=ticket,
                    source_audio_path=source_audio_path,
                    work_dir=ws.output_dir,
                    deps=swarm_deps,
                )
                ticket = final_state["ticket"]
                verdict = final_state.get("verdict")
                dsp_report = final_state.get("candidate_dsp_report") or final_state.get(
                    "dsp_report"
                )

                if (
                    gdrive_server is not None
                    and ticket.status == "completed"
                    and "dj_tagged_wav" in ticket.output_artifacts
                ):
                    tagged_file = Path(ticket.output_artifacts["dj_tagged_wav"])
                    if tagged_file.is_file():
                        published = gdrive_server.publish_output_to_drive(
                            verified_manifest,
                            tagged_file,
                        )
                        ticket = ticket.model_copy(
                            update={
                                "output_artifacts": {
                                    **ticket.output_artifacts,
                                    "drive_output_file_id": str(published["file_id"]),
                                }
                            }
                        )

        if hive_mind_store is not None:
            ticket = hive_mind_store.upsert_job_ticket(ticket)
    finally:
        if hive_mind_store is not None and lease_acquired:
            hive_mind_store.release_lease(ticket.job_id, lease_owner)

    summary_md = render_summary_markdown(
        ticket,
        manifest=verified_manifest,
        verdict=verdict,
        dsp_report=dsp_report,
        route_decision=decision,
    )
    written_path = (
        write_summary_markdown(summary_path, summary_md) if summary_path is not None else None
    )

    return OrchestratorRunResult(
        ticket=ticket,
        route_decision=decision,
        summary_markdown=summary_md,
        summary_path=written_path,
        verdict=verdict,
        colab_notebook_path=colab_notebook_path,
    )


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes", "on")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint invoked by `.github/workflows/swarm_dispatch.yml`."""
    parser = argparse.ArgumentParser(description="Audio-swarm $0 Cloud Orchestrator CLI")
    parser.add_argument("--filename", required=True, help="Input track filename in Drive /Input")
    parser.add_argument(
        "--genre",
        default="uk_garage",
        choices=["uk_garage", "speed_garage", "bassline", "tech_house"],
    )
    parser.add_argument("--rights-confirmed", default="false")
    parser.add_argument("--private-unreleased", default="true")
    parser.add_argument("--workload", default="drop_preview_16bar")
    parser.add_argument("--summary-path", default="SUMMARY.md")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rights_ok = _parse_bool(args.rights_confirmed)
    is_private = _parse_bool(args.private_unreleased)
    genre: TargetGenre = args.genre
    workload: WorkloadType = args.workload

    track_id = uuid4()
    manifest = TrackManifest(
        track_id=track_id,
        source_drive_file_id=f"dispatch:{args.filename}",
        source_sha256="0" * 64,
        original_filename=args.filename,
        staging_b2_key=f"staging/{track_id}/{args.filename}",
        duration_sec=180.0,
        rights_attestation_confirmed=rights_ok,
        is_private_unreleased=is_private,
        target_genre=genre,
    )

    result = run_orchestrated_job(
        manifest=manifest,
        workload=workload,
        summary_path=Path(args.summary_path),
    )
    print(
        f"Orchestrated job {result.ticket.job_id}: tier={result.route_decision.compute_tier} "
        f"status={result.ticket.status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
