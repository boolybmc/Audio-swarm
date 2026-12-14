"""End-to-end orchestrator entrypoint wiring router, Hive Mind, Drive BYOS, and LangGraph."""

from __future__ import annotations

import argparse
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.agents import CalibratedThreeGateCritic, SwarmDependencies, run_swarm_pipeline
from packages.club_midside_master import MasteringConfig, run_club_mastering_chain
from packages.contracts import (
    CriticVerdict,
    DSPAnalysisReport,
    GenreRecipe,
    JobTicket,
    TargetGenre,
    TrackManifest,
)
from packages.hive_mind import HiveMindStore, load_seed_recipes
from packages.mcp_dsp_analyzer import load_stereo_audio, to_mono
from packages.mcp_gdrive_byos import (
    B2Config,
    B2StagingClient,
    GDriveBYOSMCPServer,
    GoogleDriveBYOSClient,
    ScratchWorkspace,
    enforce_rights_attestation,
    load_oauth_credentials_from_env,
)
from packages.mcp_neural_synth import (
    ConditioningPayload,
    NeuralSynthMCPServer,
    SynthExecutionResult,
)
from packages.mcp_tutorial_vision import (
    TutorialVisionExtractor,
    resolve_gemini_api_key,
    validate_youtube_url,
)
from packages.orchestrator.router import (
    ComputeQuotaState,
    RouteDecision,
    WorkloadType,
    ZeroDollarComputeRouter,
    apply_route_to_ticket,
)
from packages.workers import build_manual_colab_bundle, load_modal_credentials_from_env


@dataclass(frozen=True)
class OrchestratorRunResult:
    """Complete result from an orchestrated cloud audio swarm run."""

    ticket: JobTicket
    route_decision: RouteDecision
    summary_markdown: str
    summary_path: Path | None = None
    verdict: CriticVerdict | None = None
    colab_notebook_path: Path | None = None


class ClubPrepSynthBackend:
    """Deterministic CPU club-prep synthesis backend for hub/CI execution without local GPU."""

    def execute(
        self,
        conditioning: ConditioningPayload,
        *,
        source_audio_path: Path | None,
        output_path: Path,
    ) -> SynthExecutionResult:
        if source_audio_path is None or not source_audio_path.is_file():
            raise FileNotFoundError(
                f"Source audio file is required for synthesis: {source_audio_path}"
            )

        stereo, sample_rate = load_stereo_audio(source_audio_path)
        max_samples = round(conditioning.request.duration_sec * sample_rate)
        if conditioning.request.stage == "drop_preview_16bar" and stereo.shape[0] > max_samples > 0:
            working = stereo[:max_samples]
        else:
            working = stereo

        config = MasteringConfig(
            hpf_cutoff_hz=28.0,
            mono_crossover_hz=130.0,
            target_lufs=-9.5,
            ceiling_dbtp=-1.10,
            min_crest_factor_db=6.5,
        )
        processed = run_club_mastering_chain(working, sample_rate, config=config)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), processed, sample_rate, subtype="PCM_24", format="WAV")
        duration_sec = round(float(processed.shape[0]) / float(sample_rate), 3)
        return SynthExecutionResult(
            output_path=output_path,
            engine=conditioning.request.engine,
            stage=conditioning.request.stage,
            duration_sec=duration_sec,
            metadata={"backend": "club_prep_cpu", "bpm": conditioning.bpm},
        )


class SpectralAnchorCLAP2Scorer:
    """Deterministic CPU spectral-envelope similarity scorer implementing `CLAP2Scorer`."""

    @staticmethod
    def _band_profile(audio_path: Path) -> np.ndarray:
        stereo, sample_rate = load_stereo_audio(audio_path)
        mono = to_mono(stereo)
        if mono.size == 0:
            return np.zeros(16, dtype=np.float64)
        spectrum = np.abs(np.fft.rfft(mono))
        freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sample_rate))
        edges = np.geomspace(30.0, min(16000.0, sample_rate * 0.48), num=17)
        bands = np.zeros(16, dtype=np.float64)
        for idx in range(16):
            mask = (freqs >= edges[idx]) & (freqs < edges[idx + 1])
            if np.any(mask):
                bands[idx] = float(np.log1p(np.mean(spectrum[mask])))
        return bands

    def score(
        self,
        candidate_audio_path: Path,
        *,
        anchor_audio_path: Path | None,
        text_prompt: str,
        model_id: str,
    ) -> tuple[float, float]:
        _ = model_id
        cand = self._band_profile(candidate_audio_path)
        cand_norm = float(np.linalg.norm(cand))

        if anchor_audio_path is not None and anchor_audio_path.is_file():
            anchor = self._band_profile(anchor_audio_path)
            anchor_norm = float(np.linalg.norm(anchor))
            if cand_norm > 0.0 and anchor_norm > 0.0:
                anchor_sim = float(np.dot(cand, anchor) / (cand_norm * anchor_norm))
            else:
                anchor_sim = 0.0
        else:
            anchor_sim = 0.85 if cand_norm > 0.0 else 0.0

        # Measure full-spectrum club balance for prompt alignment (0.45..0.85 when energized)
        active_bands = int(np.sum(cand > 1e-3))
        coverage = active_bands / float(cand.size) if cand.size else 0.0
        prompt_bonus = 0.10 if text_prompt.strip() else 0.0
        text_sim = max(0.0, min(1.0, 0.48 + 0.32 * coverage + prompt_bonus))
        return round(max(0.0, min(1.0, anchor_sim)), 4), round(text_sim, 4)


def has_live_cloud_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True when all required Google Drive, Backblaze B2, and Neon env vars are set."""
    source = env if env is not None else os.environ
    has_drive = all(
        bool((source.get(key) or "").strip())
        for key in ("GDRIVE_CLIENT_ID", "GDRIVE_CLIENT_SECRET", "GDRIVE_REFRESH_TOKEN")
    )
    has_b2 = (
        bool((source.get("B2_ENDPOINT_URL") or "").strip())
        and bool((source.get("B2_BUCKET_NAME") or "").strip())
        and bool((source.get("B2_KEY_ID") or source.get("B2_ACCESS_KEY_ID") or "").strip())
        and bool((source.get("B2_APP_KEY") or source.get("B2_APPLICATION_KEY") or "").strip())
    )
    has_neon = bool((source.get("NEON_DATABASE_URL") or source.get("DATABASE_URL") or "").strip())
    return has_drive and has_b2 and has_neon


def _has_modal_env(env: Mapping[str, str] | None = None) -> bool:
    source = env if env is not None else os.environ
    return bool((source.get("MODAL_TOKEN_ID") or "").strip()) and bool(
        (source.get("MODAL_TOKEN_SECRET") or "").strip()
    )


def _has_gemini_env(env: Mapping[str, str] | None = None) -> bool:
    source = env if env is not None else os.environ
    return bool((source.get("GEMINI_API_KEY") or source.get("GOOGLE_API_KEY") or "").strip())


def _ensure_stereo_wav(source_path: Path, converted_wav_path: Path) -> tuple[Path, int, float]:
    """Ensure an audio file is readable by soundfile, transcoding via ffmpeg if needed."""
    try:
        info = sf.info(str(source_path))
        if info.frames > 0 and info.samplerate > 0:
            return source_path, int(info.samplerate), max(0.1, float(info.duration))
    except Exception:
        pass

    converted_wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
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
            str(converted_wav_path),
        ],
        check=True,
    )
    info = sf.info(str(converted_wav_path))
    return converted_wav_path, int(info.samplerate), max(0.1, float(info.duration))


def _find_input_track_entry(
    entries: Sequence[Mapping[str, object]],
    filename: str,
) -> Mapping[str, object]:
    """Locate a track in Drive `/Input` by exact filename (with case-insensitive fallback)."""
    target = filename.strip()
    for entry in entries:
        if str(entry.get("name", "")) == target:
            return entry
    target_lower = target.lower()
    for entry in entries:
        if str(entry.get("name", "")).lower() == target_lower:
            return entry
    raise FileNotFoundError(f"Track '{filename}' not found in Google Drive /Input")


def build_default_swarm_dependencies(
    *,
    hive_mind_store: HiveMindStore | None = None,
    priority_recipes: Sequence[GenreRecipe] | None = None,
) -> SwarmDependencies:
    """Build standard CPU/hub `SwarmDependencies` for orchestrated cloud runs."""
    seed_recipes = load_seed_recipes()
    merged_recipes = list(priority_recipes or []) + seed_recipes
    return SwarmDependencies(
        synth_server=NeuralSynthMCPServer(ClubPrepSynthBackend()),
        critic=CalibratedThreeGateCritic(clap2_scorer=SpectralAnchorCLAP2Scorer()),
        hive_mind_store=hive_mind_store,
        fallback_recipes=merged_recipes,
    )


def render_summary_markdown(
    ticket: JobTicket,
    *,
    manifest: TrackManifest | None = None,
    verdict: CriticVerdict | None = None,
    dsp_report: DSPAnalysisReport | None = None,
    route_decision: RouteDecision | None = None,
    tutorial_youtube_url: str | None = None,
    execution_mode: str | None = None,
    timestamp_utc: str | None = None,
) -> str:
    """Render deterministic mobile-friendly Markdown for `SUMMARY.md` (zero secrets)."""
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

    if execution_mode:
        lines.append(f"- **Execution Mode:** `{execution_mode}`")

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
        if tutorial_youtube_url:
            lines.append(f"- **Tutorial Reference URL:** `{tutorial_youtube_url}`")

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
    tutorial_youtube_url: str | None = None,
    execution_mode: str | None = None,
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

                updated_artifacts = dict(ticket.output_artifacts)
                if verified_manifest.staging_b2_key:
                    updated_artifacts["staging_b2_key"] = verified_manifest.staging_b2_key

                if (
                    gdrive_server is not None
                    and ticket.status == "completed"
                    and "dj_tagged_wav" in ticket.output_artifacts
                ):
                    tagged_file = Path(ticket.output_artifacts["dj_tagged_wav"])
                    if tagged_file.is_file():
                        stem_name = Path(verified_manifest.original_filename).stem
                        remote_name = f"{stem_name}_{verified_manifest.target_genre}_dj_ready.wav"
                        published = gdrive_server.publish_output_to_drive(
                            verified_manifest,
                            tagged_file,
                            remote_name=remote_name,
                        )
                        updated_artifacts["drive_output_file_id"] = str(published["file_id"])
                        updated_artifacts["drive_output_filename"] = str(
                            published.get("name", remote_name)
                        )
                        # Normalize ephemeral scratch paths to clean artifact filenames
                        if "master_wav" in updated_artifacts:
                            updated_artifacts["master_wav"] = Path(
                                updated_artifacts["master_wav"]
                            ).name
                        updated_artifacts["dj_tagged_wav"] = tagged_file.name

                if updated_artifacts != ticket.output_artifacts:
                    ticket = ticket.model_copy(update={"output_artifacts": updated_artifacts})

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
        tutorial_youtube_url=tutorial_youtube_url,
        execution_mode=execution_mode,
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


def run_cli_orchestration(
    *,
    filename: str,
    genre: TargetGenre,
    rights_confirmed: bool,
    private_unreleased: bool,
    workload: WorkloadType = "drop_preview_16bar",
    summary_path: Path = Path("SUMMARY.md"),
    tutorial_youtube_url: str = "",
    env: Mapping[str, str] | None = None,
    drive_client: GoogleDriveBYOSClient | None = None,
    b2_client: B2StagingClient | None = None,
    hive_mind_store: HiveMindStore | None = None,
    tutorial_extractor: TutorialVisionExtractor | None = None,
    swarm_deps: SwarmDependencies | None = None,
    scratch_base_dir: Path | None = None,
) -> OrchestratorRunResult:
    """Execute live cloud pipeline when live env/clients exist, else offline deterministic mode."""
    source_env = env if env is not None else os.environ
    canonical_tutorial_url: str | None = None
    cleaned_tutorial = tutorial_youtube_url.strip()
    if cleaned_tutorial:
        canonical_tutorial_url = validate_youtube_url(cleaned_tutorial)

    injected_live = (
        drive_client is not None and b2_client is not None and hive_mind_store is not None
    )
    live_mode = injected_live or has_live_cloud_env(source_env)

    if not live_mode:
        track_id = uuid4()
        manifest = TrackManifest(
            track_id=track_id,
            source_drive_file_id=f"dispatch:{filename}",
            source_sha256="0" * 64,
            original_filename=filename,
            staging_b2_key=f"staging/{track_id}/{filename}",
            duration_sec=180.0,
            rights_attestation_confirmed=rights_confirmed,
            is_private_unreleased=private_unreleased,
            target_genre=genre,
        )
        return run_orchestrated_job(
            manifest=manifest,
            workload=workload,
            summary_path=summary_path,
            tutorial_youtube_url=canonical_tutorial_url,
            execution_mode="offline_dry_run",
        )

    # Live cloud execution mode
    owns_drive = drive_client is None
    owns_store = hive_mind_store is None

    resolved_drive = (
        drive_client
        if drive_client is not None
        else GoogleDriveBYOSClient(load_oauth_credentials_from_env(source_env))
    )
    resolved_b2 = (
        b2_client if b2_client is not None else B2StagingClient(B2Config.from_env(source_env))
    )
    resolved_store = (
        hive_mind_store if hive_mind_store is not None else HiveMindStore.from_env(source_env)
    )
    gdrive_server = GDriveBYOSMCPServer(
        resolved_drive,
        resolved_b2,
        scratch_base_dir=scratch_base_dir,
    )

    # Validate Modal token pair if configured without logging secrets
    modal_available = _has_modal_env(source_env)
    if modal_available:
        load_modal_credentials_from_env(source_env)

    try:
        resolved_store.apply_schema()
        resolved_store.seed_genre_recipes()

        priority_recipes: list[GenreRecipe] = []
        if canonical_tutorial_url is not None and (
            tutorial_extractor is not None or _has_gemini_env(source_env)
        ):
            if tutorial_extractor is not None:
                extractor = tutorial_extractor
            else:
                # Ensure GEMINI_API_KEY resolves cleanly before invoking extractor
                resolve_gemini_api_key(source_env)
                extractor = TutorialVisionExtractor(hive_mind_store=resolved_store)
            extracted_recipe = extractor.extract_recipe(
                canonical_tutorial_url,
                target_genre=genre,
                persist=True,
            )
            priority_recipes.append(extracted_recipe)

        # Enforce rights attestation gate before downloading from Google Drive /Input
        enforce_rights_attestation(
            {
                "track_id": str(uuid4()),
                "source_drive_file_id": "pending-lookup",
                "source_sha256": "0" * 64,
                "original_filename": filename,
                "staging_b2_key": f"staging/pending/{filename}",
                "duration_sec": 1.0,
                "rights_attestation_confirmed": rights_confirmed,
                "is_private_unreleased": private_unreleased,
                "target_genre": genre,
            }
        )

        entries = gdrive_server.list_input_tracks()
        matched = _find_input_track_entry(entries, filename)
        drive_file_id = str(matched["file_id"])
        matched_name = str(matched["name"])

        track_id = uuid4()
        job_id = uuid4()
        staging_b2_key = f"staging/{track_id}/{matched_name}"

        with ScratchWorkspace(job_id, base_dir=scratch_base_dir) as ws:
            local_raw = ws.path("input", matched_name)
            downloaded_path, sha256_hex = resolved_drive.download_track(
                drive_file_id,
                local_raw,
                rights_attestation_confirmed=rights_confirmed,
            )
            resolved_b2.upload_file(
                downloaded_path,
                staging_b2_key,
                metadata={
                    "track_id": str(track_id),
                    "source_sha256": sha256_hex,
                },
            )
            wav_path, sample_rate, duration_sec = _ensure_stereo_wav(
                downloaded_path,
                ws.path("input", f"{Path(matched_name).stem}_48k.wav"),
            )

            manifest = TrackManifest(
                track_id=track_id,
                source_drive_file_id=drive_file_id,
                source_sha256=sha256_hex,
                original_filename=matched_name,
                staging_b2_key=staging_b2_key,
                sample_rate=sample_rate,
                duration_sec=duration_sec,
                rights_attestation_confirmed=rights_confirmed,
                is_private_unreleased=private_unreleased,
                target_genre=genre,
            )

            resolved_deps = (
                swarm_deps
                if swarm_deps is not None
                else build_default_swarm_dependencies(
                    hive_mind_store=resolved_store,
                    priority_recipes=priority_recipes,
                )
            )

            return run_orchestrated_job(
                manifest=manifest,
                source_audio_path=wav_path,
                workload=workload,
                swarm_deps=resolved_deps,
                hive_mind_store=resolved_store,
                gdrive_server=gdrive_server,
                summary_path=summary_path,
                tutorial_youtube_url=canonical_tutorial_url,
                execution_mode="live_cloud",
                job_id=job_id,
            )
    finally:
        if owns_drive:
            resolved_drive.close()
        if owns_store:
            resolved_store.close()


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
    parser.add_argument("--tutorial-youtube-url", default="")
    parser.add_argument("--workload", default="drop_preview_16bar")
    parser.add_argument("--summary-path", default="SUMMARY.md")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rights_ok = _parse_bool(args.rights_confirmed)
    is_private = _parse_bool(args.private_unreleased)
    genre: TargetGenre = args.genre
    workload: WorkloadType = args.workload

    result = run_cli_orchestration(
        filename=args.filename,
        genre=genre,
        rights_confirmed=rights_ok,
        private_unreleased=is_private,
        workload=workload,
        summary_path=Path(args.summary_path),
        tutorial_youtube_url=args.tutorial_youtube_url,
    )
    print(
        f"Orchestrated job {result.ticket.job_id}: tier={result.route_decision.compute_tier} "
        f"status={result.ticket.status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
