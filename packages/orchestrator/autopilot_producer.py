"""Bounded Autopilot Producer Loop (Pass 6): Generate -> Listen -> Critique -> Mutate.

Runs up to 1..3 target tracks with 1..5 bounded attempts per track against the Harsh
5-Axis Adversarial Critic (`adversarial_critic.py`), applying hard circuit breakers
BEFORE every attempt:
- Session budget cap (`session_budget_cap_usd`, default $1.50)
- Modal monthly soft cap ($28.00 from `config/compute_policy.yaml`)
- Immediate Attempt 1 halt if `strict_neural=True` encounters a DSP fallback or missing weights

Uploads winning masters (AIFF + MP3) to `Audio-swarm/Shortlist` and writes the
secret-free Morning A&R Digest to `docs/autopilot_digest.json` plus `SUMMARY.md`,
`docs/latest_status.json`, and `docs/run_history.json`.

CLI:
    python -m packages.orchestrator.autopilot_producer --filename track.mp3 --genre uk_garage ...
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from packages.contracts import DSPAnalysisReport, TargetGenre
from packages.mcp_dsp_analyzer import analyze_track
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient
from packages.orchestrator.abc_remixer import (
    CONTOUR_STRATEGIES,
    INS_TRACK_MODES,
    REHARMONIZE_MODES,
    ContourStrategy,
    InsTrackMode,
    ReharmonizeMode,
    remix_abc_score,
)
from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    clamp_remix_strength,
    evaluate_adversarial_critic,
)
from packages.orchestrator.cluster_analyzer import compute_spectral_band_profile
from packages.orchestrator.runner import (
    DEFAULT_LATEST_STATUS_PATH,
    DEFAULT_RUN_HISTORY_PATH,
    SYNTH_ENGINE_CHOICES,
    SynthEngineChoice,
    compute_free_tier_telemetry,
    run_cli_orchestration,
    sanitize_error_message,
)
from packages.orchestrator.song_sculptor import (
    SongSculptPlan,
    should_fast_sculpt_instead_of_resynth,
)
from packages.orchestrator.taste_learner import (
    extract_dsp_signature,
    score_candidate_taste_affinity,
)
from packages.orchestrator.taste_memory import (
    DEFAULT_TASTE_MEMORY_JSON_PATH,
    ProducerTasteProfile,
    TasteMemoryStore,
    load_producer_taste_profile,
)
from packages.workers import StrictNeuralExecutionError, load_modal_policy

DEFAULT_AUTOPILOT_DIGEST_PATH = Path("docs/autopilot_digest.json")
MAX_AUTOPILOT_TRACKS = 3
MAX_AUTOPILOT_ATTEMPTS = 5
NOMINAL_ATTEMPT_GPU_COST_USD = 0.08  # ~6 min L4 @ $0.80/hr against $30/mo Starter credit

AutopilotStatus = Literal[
    "completed",
    "partial",
    "halted_budget",
    "halted_modal_cap",
    "halted_strict_neural",
    "failed",
]


@dataclass(frozen=True)
class AttemptRunOutcome:
    """Result returned by a single autopilot attempt execution before harsh critique."""

    job_id: str
    audio_path: Path | None
    aiff_path: Path | None = None
    mp3_path: Path | None = None
    drive_aiff_link: str | None = None
    drive_mp3_link: str | None = None
    is_fallback: bool = False
    fallback_reason: str | None = None
    estimated_cost_usd: float = NOMINAL_ATTEMPT_GPU_COST_USD
    clap2_anchor_sim: float | None = None
    engine_used: str = ""
    model_mode: str = ""
    dub_mp3_path: Path | None = None
    drive_dub_mp3_link: str | None = None
    drive_acapella_mp3_link: str | None = None
    drive_stems_pack_link: str | None = None
    clap2_text_sim: float | None = None
    clap2_scorer_mode: str | None = None
    clap2_tunejury_score: float | None = None
    dsp_report: DSPAnalysisReport | None = None
    synth_b2_key: str | None = None
    reference_groove_profile: Any = None
    drive_aiff_file_id: str | None = None
    drive_mp3_file_id: str | None = None


AttemptExecutor = Callable[[dict[str, Any]], AttemptRunOutcome]
CriticEvaluator = Callable[[AttemptRunOutcome, dict[str, Any]], AdversarialCritique]


@dataclass(frozen=True)
class AutopilotSessionConfig:
    """Bounded configuration for an Autopilot Producer session."""

    filenames: tuple[str, ...]
    target_genre: TargetGenre = "uk_garage"
    engine: SynthEngineChoice = "ace_step_15_xl"
    target_tracks: int = 2
    max_attempts: int = 4
    pass_score_threshold: float = 8.5
    session_budget_cap_usd: float = 1.50
    strict_neural: bool = True
    rights_attestation_confirmed: bool = False
    is_private_unreleased: bool = False
    creative_prompt: str = ""
    initial_remix_strength: float = 0.65
    reference_cluster_json: str = "[]"
    load_palette_id: str = ""
    lora_adapter_name: str = ""
    lora_scale: float = 0.75
    auto_serato_hotcues: bool = True
    pre_clean_vocals: bool = False
    quality_mode: str = "studio"
    stemfx_transfer: bool = False
    club_humanizer: bool | None = None
    club_humanize_stems: bool = False
    dj_extended_mix: bool = False
    vocal_mode: str = "auto"
    melodic_density: str = "auto"
    target_bpm: float | None = None
    abc_score: str = ""
    abc_contour_strategy: ContourStrategy = "core_preserving"
    abc_core_similarity: float = 0.30
    abc_variation_strength: float = 0.65
    abc_rhythm_jitter: float = 0.00
    abc_reharmonize_mode: ReharmonizeMode = "keep_chords"
    abc_ins_track_mode: InsTrackMode = "clear_to_rests"
    abc_seed: int = 42
    summary_path: Path = Path("SUMMARY.md")
    digest_path: Path = DEFAULT_AUTOPILOT_DIGEST_PATH
    latest_status_path: Path = DEFAULT_LATEST_STATUS_PATH
    run_history_path: Path = DEFAULT_RUN_HISTORY_PATH
    taste_memory_path: Path = DEFAULT_TASTE_MEMORY_JSON_PATH


@dataclass(frozen=True)
class AutopilotSessionResult:
    """Structured output + Morning A&R Digest from an Autopilot session."""

    session_id: str
    status: AutopilotStatus
    halt_reason: str | None
    digest: dict[str, Any]
    digest_path: Path
    summary_path: Path
    shortlist_winners: list[dict[str, Any]] = field(default_factory=list)


def _load_mtd_modal_spend_usd(
    run_history_path: Path,
    *,
    modal_soft_cap_usd: float,
    override_spend_usd: float | None = None,
) -> float:
    if override_spend_usd is not None:
        return max(0.0, float(override_spend_usd))
    if not run_history_path.is_file():
        return 0.0
    try:
        raw = json.loads(run_history_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    runs = raw.get("runs", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    mtd = compute_free_tier_telemetry(runs, modal_soft_cap_usd=modal_soft_cap_usd)
    return max(0.0, float(mtd.get("modal_est_spend_usd", 0.0)))


def _upload_winner_to_shortlist(
    drive_client: GoogleDriveBYOSClient | None,
    *,
    aiff_path: Path | None,
    mp3_path: Path | None,
    dub_mp3_path: Path | None = None,
    track_stem: str,
    genre: str,
    attempt_num: int,
    rights_confirmed: bool,
) -> dict[str, str]:
    """Upload winning AIFF + MP3 (+ optional Club Dub MP3) masters into `Audio-swarm/Shortlist`."""
    if drive_client is None or not rights_confirmed:
        return {}
    links: dict[str, str] = {}
    shortlist_folder_id = drive_client.resolve_shortlist_folder_id(create_if_missing=True)
    links["shortlist_folder_id"] = shortlist_folder_id

    if aiff_path is not None and aiff_path.is_file():
        aiff_entry = drive_client.upload_shortlist(
            aiff_path,
            shortlist_folder_id=shortlist_folder_id,
            remote_name=f"{track_stem}_{genre}_shortlist_a{attempt_num}.aiff",
        )
        links["shortlist_aiff_file_id"] = aiff_entry.file_id
        links["shortlist_aiff_link"] = (
            aiff_entry.web_view_link or f"https://drive.google.com/file/d/{aiff_entry.file_id}/view"
        )
    if mp3_path is not None and mp3_path.is_file():
        mp3_entry = drive_client.upload_shortlist(
            mp3_path,
            shortlist_folder_id=shortlist_folder_id,
            remote_name=f"{track_stem}_{genre}_shortlist_a{attempt_num}.mp3",
        )
        links["shortlist_mp3_file_id"] = mp3_entry.file_id
        links["shortlist_mp3_link"] = (
            mp3_entry.web_view_link or f"https://drive.google.com/file/d/{mp3_entry.file_id}/view"
        )
    if dub_mp3_path is not None and dub_mp3_path.is_file():
        dub_entry = drive_client.upload_shortlist(
            dub_mp3_path,
            shortlist_folder_id=shortlist_folder_id,
            remote_name=f"{track_stem}_{genre}_shortlist_a{attempt_num}_dub.mp3",
        )
        links["shortlist_dub_mp3_file_id"] = dub_entry.file_id
        links["shortlist_dub_mp3_link"] = (
            dub_entry.web_view_link or f"https://drive.google.com/file/d/{dub_entry.file_id}/view"
        )
    return links


def _render_autopilot_summary_markdown(digest: Mapping[str, Any]) -> str:
    """Render concise secret-free Morning A&R Digest into `SUMMARY.md`."""
    winners = list(digest.get("shortlist_winners") or [])
    tracks = list(digest.get("tracks") or [])
    lines = [
        "# Audio-Swarm Autopilot — Morning A&R Digest",
        "",
        f"- **Session ID:** `{digest['session_id']}`",
        f"- **Status:** `{digest['status']}`"
        + (f" (`{digest['halt_reason']}`)" if digest.get("halt_reason") else ""),
        f"- **Genre / Engine:** `{digest['target_genre']}` / `{digest['engine']}`",
        f"- **Pass Bar:** `{digest['pass_score_threshold']:.1f} / 10.0` (zero hard red flags)",
        f"- **Winners Shortlisted:** `{len(winners)} / {digest['target_tracks']}`",
        f"- **Session Budget Used:** `${digest['session_spend_usd']:.2f} / "
        f"${digest['session_budget_cap_usd']:.2f}` "
        f"(Modal MTD `${digest['modal_monthly_spend_usd']:.2f} / "
        f"${digest['modal_soft_cap_usd']:.2f}`)",
        f"- **Updated UTC:** `{digest['updated_utc']}`",
        "",
        "## Shortlist Winners (`Audio-swarm/Shortlist`)",
    ]
    if not winners:
        lines.append("- _No tracks cleared the harsh A&R pass bar during this session._")
    else:
        for w in winners:
            lines.append(
                f"- **{w['filename']}** (Attempt #{w['attempt']}) — "
                f"**{w['overall_score']:.2f}/10** | "
                f"Groove `{w['axes']['groove_pocket']:.1f}`, "
                f"Orig `{w['axes']['transformation_originality']:.1f}`, "
                f"Mix `{w['axes']['mix_artifact_audit']:.1f}`, "
                f"Arc `{w['axes']['arrangement_energy_arc']:.1f}`, "
                f"DJ `{w['axes']['dj_playability']:.1f}` — {w['harsh_verdict']}"
            )
    lines.extend(["", "## Track Attempt Ledger"])
    for tr in tracks:
        lines.append(
            f"- `{tr['filename']}`: status=`{tr['status']}`, "
            f"attempts=`{len(tr['attempts'])}`, best_score=`{tr['best_score']}`"
        )
    lines.append("")
    return "\n".join(lines)


def _update_studio_telemetry_files(
    *,
    digest: Mapping[str, Any],
    summary_path: Path,
    latest_status_path: Path,
    run_history_path: Path,
) -> None:
    """Persist secret-free SUMMARY.md, docs/latest_status.json & docs/run_history.json."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(_render_autopilot_summary_markdown(digest), encoding="utf-8")

    winners = list(digest.get("shortlist_winners") or [])
    first_winner = winners[0] if winners else None
    tracks = list(digest.get("tracks") or [])
    session_attempt_ids: set[str] = {
        str(att.get("job_id") or "").strip()
        for tr in tracks
        if isinstance(tr, Mapping)
        for att in (tr.get("attempts") or [])
        if isinstance(att, Mapping) and str(att.get("job_id") or "").strip()
    }
    best_score = max(
        (float(tr.get("best_score", 0.0)) for tr in tracks if isinstance(tr, Mapping)),
        default=0.0,
    )

    autopilot_session_meta: dict[str, Any] = {
        "session_id": digest["session_id"],
        "status": digest["status"],
        "halt_reason": digest.get("halt_reason"),
        "winners_count": len(winners),
        "target_tracks": digest["target_tracks"],
        "best_score": round(best_score, 2),
        "session_spend_usd": digest["session_spend_usd"],
        "session_budget_cap_usd": digest["session_budget_cap_usd"],
    }
    if first_winner:
        for sl_key in ("shortlist_aiff_link", "shortlist_mp3_link", "shortlist_dub_mp3_link"):
            if first_winner.get(sl_key):
                autopilot_session_meta[sl_key] = first_winner[sl_key]

    existing_latest: dict[str, Any] | None = None
    if latest_status_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            parsed_latest = json.loads(latest_status_path.read_text(encoding="utf-8"))
            if isinstance(parsed_latest, dict):
                existing_latest = parsed_latest

    existing_job_id = str(existing_latest.get("job_id") or "").strip() if existing_latest else ""
    preserve_rich_latest = bool(
        existing_latest and existing_job_id and existing_job_id in session_attempt_ids
    )

    if preserve_rich_latest and existing_latest is not None:
        latest_payload = dict(existing_latest)
        latest_payload["updated_utc"] = digest["updated_utc"]
        latest_payload["autopilot_session"] = autopilot_session_meta
        if first_winner:
            raw_arts = latest_payload.get("artifacts")
            merged_arts: dict[str, Any] = dict(raw_arts) if isinstance(raw_arts, Mapping) else {}
            if first_winner.get("shortlist_aiff_link"):
                merged_arts["shortlist_aiff_link"] = first_winner["shortlist_aiff_link"]
            if first_winner.get("shortlist_mp3_link"):
                merged_arts["shortlist_mp3_link"] = first_winner["shortlist_mp3_link"]
            if first_winner.get("shortlist_dub_mp3_link"):
                merged_arts["shortlist_dub_mp3_link"] = first_winner["shortlist_dub_mp3_link"]
            if not merged_arts.get("aiff_link"):
                merged_arts["aiff_link"] = first_winner.get(
                    "shortlist_aiff_link"
                ) or first_winner.get("drive_aiff_link")
            if not merged_arts.get("mp3_link"):
                merged_arts["mp3_link"] = first_winner.get(
                    "shortlist_mp3_link"
                ) or first_winner.get("drive_mp3_link")
            if not merged_arts.get("dub_mp3_link") and (
                first_winner.get("shortlist_dub_mp3_link") or first_winner.get("drive_dub_mp3_link")
            ):
                merged_arts["dub_mp3_link"] = first_winner.get(
                    "shortlist_dub_mp3_link"
                ) or first_winner.get("drive_dub_mp3_link")
            latest_payload["artifacts"] = merged_arts
    else:
        fallback_arts: dict[str, Any] = {
            "status": "uploaded" if first_winner else "none",
            "aiff_link": (
                (first_winner.get("shortlist_aiff_link") or first_winner.get("drive_aiff_link"))
                if first_winner
                else None
            ),
            "mp3_link": (
                (first_winner.get("shortlist_mp3_link") or first_winner.get("drive_mp3_link"))
                if first_winner
                else None
            ),
        }
        if first_winner:
            if first_winner.get("shortlist_dub_mp3_link") or first_winner.get("drive_dub_mp3_link"):
                fallback_arts["dub_mp3_link"] = first_winner.get(
                    "shortlist_dub_mp3_link"
                ) or first_winner.get("drive_dub_mp3_link")
            if first_winner.get("drive_acapella_mp3_link"):
                fallback_arts["acapella_mp3_link"] = first_winner["drive_acapella_mp3_link"]
            if first_winner.get("drive_stems_pack_link"):
                fallback_arts["stems_pack_link"] = first_winner["drive_stems_pack_link"]
        latest_payload = {
            "schema_version": "1.0",
            "started_utc": digest["started_utc"],
            "updated_utc": digest["updated_utc"],
            "job_id": digest["session_id"],
            "status": "completed" if digest["status"] in ("completed", "partial") else "failed",
            "execution_mode": "autopilot",
            "compute_tier": "modal_l4",
            "engine_requested": digest["engine"],
            "engine_used": digest["engine"],
            "target_genre": digest["target_genre"],
            "original_filename": (
                first_winner["filename"]
                if first_winner
                else (tracks[0]["filename"] if tracks else "")
            ),
            "estimated_cost_usd": digest["session_spend_usd"],
            "autopilot_session": autopilot_session_meta,
            "artifacts": fallback_arts,
            "error": digest.get("halt_reason"),
        }

    latest_status_path.parent.mkdir(parents=True, exist_ok=True)
    latest_status_path.write_text(json.dumps(latest_payload, indent=2) + "\n", encoding="utf-8")

    existing_runs: list[dict[str, Any]] = []
    if run_history_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            parsed = json.loads(run_history_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("runs"), list):
                existing_runs = [r for r in parsed["runs"] if isinstance(r, dict)]
            elif isinstance(parsed, list):
                existing_runs = [r for r in parsed if isinstance(r, dict)]

    if preserve_rich_latest:
        matched_idx = next(
            (
                idx
                for idx, row in enumerate(existing_runs)
                if str(row.get("job_id") or "").strip() == existing_job_id
            ),
            None,
        )
        if matched_idx is not None:
            existing_runs[matched_idx] = latest_payload
            updated_runs = existing_runs[:15]
        else:
            updated_runs = [latest_payload, *existing_runs][:15]
    else:
        updated_runs = [latest_payload, *existing_runs][:15]

    run_history_path.parent.mkdir(parents=True, exist_ok=True)
    run_history_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "max_entries": 15,
                "updated_utc": digest["updated_utc"],
                "runs": updated_runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_autopilot_session(
    config: AutopilotSessionConfig,
    *,
    profile: ProducerTasteProfile | None = None,
    taste_store: TasteMemoryStore | None = None,
    drive_client: GoogleDriveBYOSClient | None = None,
    attempt_executor: AttemptExecutor | None = None,
    critic_evaluator: CriticEvaluator | None = None,
    modal_monthly_spend_usd: float | None = None,
    env: Mapping[str, str] | None = None,
    gemini_client: Any = None,
) -> AutopilotSessionResult:
    """Execute the bounded Generate -> Listen -> Critique -> Mutate Autopilot loop."""
    source_env = env if env is not None else os.environ
    resolved_profile = profile if profile is not None else load_producer_taste_profile()
    modal_policy = load_modal_policy()
    modal_soft_cap = float(modal_policy.soft_cap_usd)

    target_tracks = max(
        1,
        min(
            MAX_AUTOPILOT_TRACKS,
            resolved_profile.clamp_target_tracks(config.target_tracks),
        ),
    )
    max_attempts = max(
        1,
        min(
            MAX_AUTOPILOT_ATTEMPTS,
            resolved_profile.clamp_max_attempts(config.max_attempts),
        ),
    )
    pass_threshold = max(0.0, min(10.0, float(config.pass_score_threshold)))
    budget_cap = max(0.0, float(config.session_budget_cap_usd))

    resolved_taste_store = (
        taste_store
        if taste_store is not None
        else TasteMemoryStore(json_path=config.taste_memory_path, env=source_env)
    )
    taste_context = resolved_taste_store.summarize_taste_context(limit=20)
    learned_profile = resolved_taste_store.get_learned_profile()
    learned_genre_priors = learned_profile.for_genre(config.target_genre)

    mtd_modal_spend = _load_mtd_modal_spend_usd(
        config.run_history_path,
        modal_soft_cap_usd=modal_soft_cap,
        override_spend_usd=modal_monthly_spend_usd,
    )

    session_id = f"ap-{uuid4().hex[:12]}"
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    session_spend_usd = 0.0
    halt_reason: str | None = None
    session_status: AutopilotStatus = "completed"
    shortlist_winners: list[dict[str, Any]] = []
    tracks_report: list[dict[str, Any]] = []

    cleaned_filenames = [f.strip() for f in config.filenames if f and f.strip()]
    zero_input_mode = len(cleaned_filenames) == 0
    input_tracks = (
        ["" for _ in range(target_tracks)] if zero_input_mode else cleaned_filenames[:target_tracks]
    )

    resolved_drive_client = drive_client
    if resolved_drive_client is None and all(
        (source_env.get(k) or "").strip()
        for k in ("GDRIVE_CLIENT_ID", "GDRIVE_CLIENT_SECRET", "GDRIVE_REFRESH_TOKEN")
    ):
        with contextlib.suppress(Exception):
            resolved_drive_client = GoogleDriveBYOSClient.from_env(source_env)

    attempt_scratch_dirs: list[Path] = []

    def _default_attempt_executor(params: dict[str, Any]) -> AttemptRunOutcome:
        raw_fn = str(params.get("filename") or "").strip()
        res = run_cli_orchestration(
            filename=raw_fn,
            genre=params["target_genre"],
            rights_confirmed=bool(params["rights_attestation_confirmed"]),
            private_unreleased=bool(params["is_private_unreleased"]),
            engine=params["engine"],
            creative_prompt=str(params["creative_prompt"]),
            pre_clean_vocals=bool(params["pre_clean_vocals"]),
            retake_at_sec=params.get("retake_at_sec"),
            retake_end_sec=params.get("retake_end_sec"),
            surgical_source_b2_key=str(params.get("surgical_source_b2_key") or ""),
            reference_cluster_json=str(params["reference_cluster_json"]),
            load_palette_id=str(params["load_palette_id"]),
            auto_serato_hotcues=bool(params["auto_serato_hotcues"]),
            strict_neural=bool(params["strict_neural"]),
            remix_strength=float(params["remix_strength"]),
            lora_adapter_name=str(params["lora_adapter_name"]),
            lora_scale=float(params["lora_scale"]),
            quality_mode=str(params.get("quality_mode", config.quality_mode)),
            stemfx_transfer=bool(params.get("stemfx_transfer", config.stemfx_transfer)),
            club_humanizer=params.get("club_humanizer", config.club_humanizer),
            club_humanize_stems=bool(params.get("club_humanize_stems", config.club_humanize_stems)),
            dj_extended_mix=bool(params.get("dj_extended_mix", config.dj_extended_mix)),
            vocal_mode=str(params.get("vocal_mode", config.vocal_mode) or "auto"),
            melodic_density=str(params.get("melodic_density", config.melodic_density) or "auto"),
            target_bpm=params.get("target_bpm", config.target_bpm),
            studio_mode=(
                "remix" if (raw_fn or str(params.get("sculpt_action") or "").strip()) else "create"
            ),
            main_drive_file_id=str(params.get("main_drive_file_id") or ""),
            sculpt_action=str(params.get("sculpt_action") or ""),
            sculpt_note=str(params.get("sculpt_note") or ""),
            parent_job_id=str(params.get("parent_job_id") or ""),
            stem_gains_db=params.get("stem_gains_db"),
            extra_bass_punch=bool(params.get("extra_bass_punch", False)),
            extra_dub_space=bool(params.get("extra_dub_space", False)),
            taste_memory_path=config.taste_memory_path,
            abc_score=str(params.get("abc_score") or ""),
            abc_contour_strategy=params.get("abc_contour_strategy", config.abc_contour_strategy),
            abc_core_similarity=float(
                params.get("abc_core_similarity", config.abc_core_similarity)
            ),
            abc_variation_strength=float(
                params.get("abc_variation_strength", config.abc_variation_strength)
            ),
            abc_rhythm_jitter=float(params.get("abc_rhythm_jitter", config.abc_rhythm_jitter)),
            abc_reharmonize_mode=params.get("abc_reharmonize_mode", config.abc_reharmonize_mode),
            abc_ins_track_mode=params.get("abc_ins_track_mode", config.abc_ins_track_mode),
            abc_seed=int(params.get("abc_seed", config.abc_seed)),
            summary_path=config.summary_path,
            latest_status_path=config.latest_status_path,
            run_history_path=config.run_history_path,
            drive_client=resolved_drive_client,
            env=source_env,
        )
        artifacts = dict(res.ticket.output_artifacts or {})
        model_mode = str(artifacts.get("synth_model_mode") or "")
        is_fb = "fallback" in model_mode.lower()

        local_mp3: Path | None = None
        local_aiff: Path | None = None
        local_dub_mp3: Path | None = None
        mp3_file_id = str(artifacts.get("drive_output_mp3_file_id") or "").strip()
        aiff_file_id = str(artifacts.get("drive_output_file_id") or "").strip()
        dub_mp3_file_id = str(artifacts.get("drive_output_dub_mp3_file_id") or "").strip()
        if resolved_drive_client is not None and (mp3_file_id or aiff_file_id or dub_mp3_file_id):
            attempt_dir = Path(tempfile.mkdtemp(prefix="autopilot_critic_"))
            attempt_scratch_dirs.append(attempt_dir)
            rights_ok = bool(params["rights_attestation_confirmed"])
            if mp3_file_id:
                mp3_name = str(
                    artifacts.get("drive_output_mp3_filename")
                    or f"{res.ticket.job_id}_candidate.mp3"
                )
                with contextlib.suppress(Exception):
                    dl_mp3, _ = resolved_drive_client.download_track(
                        mp3_file_id,
                        attempt_dir / mp3_name,
                        rights_attestation_confirmed=rights_ok,
                    )
                    if dl_mp3.is_file() and dl_mp3.stat().st_size > 0:
                        local_mp3 = dl_mp3
            if aiff_file_id:
                aiff_name = str(
                    artifacts.get("drive_output_filename") or f"{res.ticket.job_id}_candidate.aiff"
                )
                with contextlib.suppress(Exception):
                    dl_aiff, _ = resolved_drive_client.download_track(
                        aiff_file_id,
                        attempt_dir / aiff_name,
                        rights_attestation_confirmed=rights_ok,
                    )
                    if dl_aiff.is_file() and dl_aiff.stat().st_size > 0:
                        local_aiff = dl_aiff
            if dub_mp3_file_id:
                dub_name = str(
                    artifacts.get("drive_output_dub_mp3_filename")
                    or f"{res.ticket.job_id}_candidate_dub.mp3"
                )
                with contextlib.suppress(Exception):
                    dl_dub, _ = resolved_drive_client.download_track(
                        dub_mp3_file_id,
                        attempt_dir / dub_name,
                        rights_attestation_confirmed=rights_ok,
                    )
                    if dl_dub.is_file() and dl_dub.stat().st_size > 0:
                        local_dub_mp3 = dl_dub

        raw_tj_str = str(artifacts.get("clap2_tunejury_score") or "").strip()
        parsed_tj: float | None = None
        if raw_tj_str:
            with contextlib.suppress(ValueError):
                parsed_tj = round(float(raw_tj_str), 2)

        raw_res_dsp = getattr(res, "dsp_report", None)
        res_dsp_report = raw_res_dsp if isinstance(raw_res_dsp, DSPAnalysisReport) else None
        parsed_ref_groove: Any = None
        raw_ref_gp_str = str(artifacts.get("reference_groove_profile_json") or "").strip()
        if raw_ref_gp_str:
            with contextlib.suppress(Exception):
                from packages.orchestrator.groove_analyzer import ReferenceGrooveProfile

                gp_dict = json.loads(raw_ref_gp_str)
                if isinstance(gp_dict, Mapping) and int(gp_dict.get("reference_count", 0)) > 0:
                    parsed_ref_groove = ReferenceGrooveProfile(
                        genre=str(gp_dict.get("genre") or params["target_genre"]),
                        reference_count=int(gp_dict["reference_count"]),
                        mean_offbeat_syncopation=float(
                            gp_dict.get("mean_offbeat_syncopation", 0.30)
                        ),
                        mean_low_band_pulse_depth=float(
                            gp_dict.get("mean_low_band_pulse_depth", 0.25)
                        ),
                        mean_harmonic_clutter=float(gp_dict.get("mean_harmonic_clutter", 0.55)),
                        mean_bass_movement_flux=float(gp_dict.get("mean_bass_movement_flux", 0.15)),
                        mean_drop_energy_contrast=float(
                            gp_dict.get("mean_drop_energy_contrast", 1.18)
                        ),
                    )

        return AttemptRunOutcome(
            job_id=str(res.ticket.job_id),
            audio_path=local_mp3 or local_aiff,
            aiff_path=local_aiff,
            mp3_path=local_mp3,
            dub_mp3_path=local_dub_mp3,
            drive_aiff_link=artifacts.get("drive_output_link"),
            drive_mp3_link=artifacts.get("drive_output_mp3_link"),
            drive_dub_mp3_link=artifacts.get("drive_output_dub_mp3_link"),
            drive_acapella_mp3_link=artifacts.get("drive_output_acapella_mp3_link"),
            drive_stems_pack_link=artifacts.get("drive_output_stems_pack_link"),
            is_fallback=is_fb,
            fallback_reason=model_mode if is_fb else None,
            estimated_cost_usd=(
                0.0
                if params["engine"] in ("dsp_master_only", "symbolic_music_skill")
                else NOMINAL_ATTEMPT_GPU_COST_USD
            ),
            clap2_anchor_sim=(
                float(res.verdict.clap2_anchor_sim) if res.verdict is not None else None
            ),
            clap2_text_sim=(float(res.verdict.clap2_text_sim) if res.verdict is not None else None),
            clap2_scorer_mode=str(artifacts.get("clap2_scorer_mode") or "").strip() or None,
            clap2_tunejury_score=parsed_tj,
            engine_used=str(artifacts.get("engine_used") or params["engine"]),
            model_mode=model_mode,
            dsp_report=res_dsp_report,
            synth_b2_key=str(artifacts.get("synth_b2_key") or "").strip() or None,
            reference_groove_profile=parsed_ref_groove,
            drive_aiff_file_id=aiff_file_id or None,
            drive_mp3_file_id=mp3_file_id or None,
        )

    def _default_critic_evaluator(
        outcome: AttemptRunOutcome,
        params: dict[str, Any],
    ) -> AdversarialCritique:
        if outcome.audio_path is None or not outcome.audio_path.is_file():
            raise FileNotFoundError(
                "Candidate audio path unavailable for adversarial critic evaluation"
            )
        master_dsp: DSPAnalysisReport | None = outcome.dsp_report
        if master_dsp is None and outcome.aiff_path is not None and outcome.aiff_path.is_file():
            with contextlib.suppress(Exception):
                master_dsp = analyze_track(outcome.aiff_path)
        spec_audio_path = (
            outcome.aiff_path
            if (outcome.aiff_path is not None and outcome.aiff_path.is_file())
            else outcome.audio_path
        )
        cand_affinity: float | None = None
        if learned_profile.total_ratings > 0:
            with contextlib.suppress(Exception):
                cand_dsp = (
                    master_dsp if master_dsp is not None else analyze_track(outcome.audio_path)
                )
                cand_spec = compute_spectral_band_profile(spec_audio_path)
                cand_sig = extract_dsp_signature(cand_dsp, spectral_profile=cand_spec)
                cand_affinity = score_candidate_taste_affinity(
                    cand_sig, learned_profile, str(params["target_genre"])
                )
        is_self_sculpt = str(
            params.get("sculpt_action") or ""
        ).strip().lower() == "stem_rebalance_only" and bool(
            str(params.get("parent_job_id") or "").strip()
        )
        return evaluate_adversarial_critic(
            outcome.audio_path,
            dsp_report=master_dsp,
            target_genre=str(params["target_genre"]),
            is_private_unreleased=bool(params["is_private_unreleased"]),
            clap2_anchor_sim=(None if is_self_sculpt else outcome.clap2_anchor_sim),
            current_remix_strength=float(params["remix_strength"]),
            taste_context=taste_context,
            taste_affinity_score=cand_affinity,
            profile=resolved_profile,
            pass_threshold=pass_threshold,
            vocal_mode=str(params.get("vocal_mode", config.vocal_mode) or "auto"),
            melodic_density=str(params.get("melodic_density", config.melodic_density) or "auto"),
            reference_groove_profile=outcome.reference_groove_profile,
            is_self_sculpt_polish=is_self_sculpt,
            env=source_env,
            gemini_client=gemini_client,
        )

    exec_fn = attempt_executor if attempt_executor is not None else _default_attempt_executor
    crit_fn = critic_evaluator if critic_evaluator is not None else _default_critic_evaluator

    for track_idx, filename in enumerate(input_tracks):
        if halt_reason is not None or len(shortlist_winners) >= target_tracks:
            break

        display_filename = filename.strip() or f"original_{config.target_genre}_{track_idx + 1}.wav"

        seed_strength = config.initial_remix_strength
        if (
            abs(float(config.initial_remix_strength) - 0.65) < 1e-6
            and learned_genre_priors is not None
            and learned_genre_priors.optimal_remix_strength is not None
        ):
            seed_strength = float(learned_genre_priors.optimal_remix_strength)
        remix_strength = clamp_remix_strength(seed_strength)
        pre_clean = bool(
            config.pre_clean_vocals
            or (
                learned_genre_priors is not None
                and learned_genre_priors.recommended_pre_clean_vocals
            )
        )
        stemfx_enabled = bool(
            config.stemfx_transfer
            or (
                learned_genre_priors is not None
                and learned_genre_priors.recommended_stemfx_transfer
            )
        )
        retake_at_sec: float | None = None
        retake_end_sec: float | None = None
        surgical_source_b2_key: str = ""
        chain_mrt3_role: str | None = None
        smart_sculpt_plan_next: SongSculptPlan | None = None
        smart_sculpt_drive_id_next: str = ""
        smart_sculpt_parent_job_next: str = ""
        smart_sculpt_used = False
        active_vocal_mode = str(config.vocal_mode or "auto").strip().lower()
        active_melodic_density = str(config.melodic_density or "auto").strip().lower()
        active_lora_scale = float(config.lora_scale)
        base_abc = config.abc_score.strip()
        abc_seed = int(config.abc_seed)
        abc_core_similarity = max(0.0, min(1.0, float(config.abc_core_similarity)))
        abc_reharmonize_mode: ReharmonizeMode = config.abc_reharmonize_mode
        abc_strategy: ContourStrategy = config.abc_contour_strategy
        prompt_parts = [config.creative_prompt.strip()] if config.creative_prompt.strip() else []
        if taste_context.strip():
            prompt_parts.append(f"Taste Context: {taste_context}")

        attempts_log: list[dict[str, Any]] = []
        best_score = 0.0
        track_status = "killed"
        active_engine: str = config.engine

        for attempt_num in range(1, max_attempts + 1):
            # HARD CIRCUIT BREAKER 1: Session budget cap BEFORE every attempt
            if session_spend_usd >= budget_cap:
                halt_reason = (
                    f"session_budget_cap_reached: ${session_spend_usd:.2f} >= ${budget_cap:.2f}"
                )
                session_status = "halted_budget"
                break

            # HARD CIRCUIT BREAKER 2: Modal $28.00 monthly soft cap BEFORE every attempt
            if (mtd_modal_spend + session_spend_usd) >= modal_soft_cap:
                halt_reason = (
                    f"modal_monthly_soft_cap_reached: "
                    f"${mtd_modal_spend + session_spend_usd:.2f} >= ${modal_soft_cap:.2f}"
                )
                session_status = "halted_modal_cap"
                break

            active_abc_res = (
                remix_abc_score(
                    base_abc,
                    contour_strategy=abc_strategy,
                    core_similarity=abc_core_similarity,
                    variation_strength=config.abc_variation_strength,
                    rhythm_jitter=config.abc_rhythm_jitter,
                    reharmonize_mode=abc_reharmonize_mode,
                    ins_track_mode=config.abc_ins_track_mode,
                    seed=abc_seed,
                )
                if base_abc
                else None
            )

            attempt_params: dict[str, Any] = {
                "session_id": session_id,
                "track_index": track_idx,
                "attempt": attempt_num,
                "filename": filename,
                "display_filename": display_filename,
                "target_genre": config.target_genre,
                "engine": active_engine,
                "strict_neural": config.strict_neural,
                "rights_attestation_confirmed": config.rights_attestation_confirmed,
                "is_private_unreleased": config.is_private_unreleased,
                "remix_strength": remix_strength,
                "pre_clean_vocals": pre_clean,
                "stemfx_transfer": stemfx_enabled,
                "quality_mode": config.quality_mode,
                "retake_at_sec": retake_at_sec,
                "retake_end_sec": retake_end_sec,
                "surgical_source_b2_key": surgical_source_b2_key,
                "chain_mrt3_role": chain_mrt3_role,
                "creative_prompt": " | ".join(p for p in prompt_parts if p),
                "reference_cluster_json": config.reference_cluster_json,
                "load_palette_id": config.load_palette_id,
                "lora_adapter_name": config.lora_adapter_name,
                "lora_scale": round(active_lora_scale, 3),
                "auto_serato_hotcues": config.auto_serato_hotcues,
                "club_humanizer": config.club_humanizer,
                "club_humanize_stems": config.club_humanize_stems,
                "dj_extended_mix": config.dj_extended_mix,
                "vocal_mode": active_vocal_mode,
                "melodic_density": active_melodic_density,
            }
            if smart_sculpt_plan_next is not None and smart_sculpt_drive_id_next:
                attempt_params["main_drive_file_id"] = smart_sculpt_drive_id_next
                attempt_params["sculpt_action"] = smart_sculpt_plan_next.sculpt_action
                attempt_params["sculpt_note"] = smart_sculpt_plan_next.sculpt_note
                attempt_params["parent_job_id"] = smart_sculpt_parent_job_next
                attempt_params["stem_gains_db"] = dict(smart_sculpt_plan_next.stem_gains_db)
                attempt_params["extra_bass_punch"] = bool(smart_sculpt_plan_next.extra_bass_punch)
                attempt_params["extra_dub_space"] = bool(smart_sculpt_plan_next.extra_dub_space)
                # One-shot consumption so subsequent attempts return to full synthesis if needed
                smart_sculpt_plan_next = None
                smart_sculpt_drive_id_next = ""
                smart_sculpt_parent_job_next = ""
                smart_sculpt_used = True
            if active_abc_res is not None:
                attempt_params["abc_score"] = active_abc_res.to_wrapped_abc()
                attempt_params["abc_score_raw"] = active_abc_res.remixed_abc
                attempt_params["recommended_max_duration"] = active_abc_res.recommended_max_duration
                attempt_params["abc_seed"] = abc_seed
                attempt_params["abc_core_similarity"] = abc_core_similarity
                attempt_params["abc_variation_strength"] = config.abc_variation_strength
                attempt_params["abc_rhythm_jitter"] = config.abc_rhythm_jitter
                attempt_params["abc_reharmonize_mode"] = abc_reharmonize_mode
                attempt_params["abc_ins_track_mode"] = config.abc_ins_track_mode
                attempt_params["abc_contour_strategy"] = abc_strategy
                attempt_params["abc_remix_telemetry"] = active_abc_res.similarity_report.to_dict()

            try:
                outcome = exec_fn(attempt_params)
            except StrictNeuralExecutionError as strict_exc:
                err_txt = sanitize_error_message(strict_exc, source_env)
                attempts_log.append(
                    {
                        "attempt": attempt_num,
                        "status": "halted_strict_neural",
                        "remix_strength": remix_strength,
                        "pre_clean_vocals": pre_clean,
                        "retake_at_sec": retake_at_sec,
                        "retake_end_sec": retake_end_sec,
                        "error": err_txt,
                    }
                )
                halt_reason = f"strict_neural_fallback_halt: {err_txt}"
                session_status = "halted_strict_neural"
                track_status = "halted_strict_neural"
                break
            except Exception as run_exc:
                err_txt = sanitize_error_message(run_exc, source_env)[:240]
                attempts_log.append(
                    {
                        "attempt": attempt_num,
                        "status": "attempt_failed",
                        "remix_strength": remix_strength,
                        "pre_clean_vocals": pre_clean,
                        "retake_at_sec": retake_at_sec,
                        "retake_end_sec": retake_end_sec,
                        "error": err_txt,
                    }
                )
                has_prior_success = any(
                    a.get("overall_score") is not None for a in attempts_log[:-1]
                )
                retake_at_sec = None
                retake_end_sec = None
                surgical_source_b2_key = ""
                if not has_prior_success and attempt_num == 1 and config.strict_neural:
                    track_status = "attempt_failed"
                    break
                if has_prior_success:
                    break
                continue

            session_spend_usd = round(
                session_spend_usd + max(0.0, float(outcome.estimated_cost_usd)),
                4,
            )

            # HARD CIRCUIT BREAKER 3: Halt immediately on Attempt 1 if strict_neural hit fallback
            if attempt_num == 1 and config.strict_neural and outcome.is_fallback:
                fb_detail = outcome.fallback_reason or outcome.model_mode or "dsp_fallback"
                attempts_log.append(
                    {
                        "attempt": attempt_num,
                        "job_id": outcome.job_id,
                        "status": "halted_strict_neural",
                        "is_fallback": True,
                        "fallback_reason": fb_detail,
                        "remix_strength": remix_strength,
                    }
                )
                halt_reason = f"strict_neural_fallback_halt: attempt_1_dsp_fallback ({fb_detail})"
                session_status = "halted_strict_neural"
                track_status = "halted_strict_neural"
                break

            # Listen + Harsh 5-Axis Adversarial Critique (always wipe temp scratch in finally)
            try:
                critique = crit_fn(outcome, attempt_params)
                best_score = max(best_score, critique.overall_score)

                attempt_record: dict[str, Any] = {
                    "attempt": attempt_num,
                    "job_id": outcome.job_id,
                    "engine_used": outcome.engine_used or config.engine,
                    "model_mode": outcome.model_mode,
                    "is_fallback": outcome.is_fallback,
                    "remix_strength": remix_strength,
                    "pre_clean_vocals": pre_clean,
                    "retake_at_sec": retake_at_sec,
                    "retake_end_sec": retake_end_sec,
                    "chain_mrt3_role": chain_mrt3_role,
                    "estimated_cost_usd": round(max(0.0, float(outcome.estimated_cost_usd)), 4),
                    "overall_score": critique.overall_score,
                    "passed": critique.passed,
                    "hard_red_flags": list(critique.hard_red_flags),
                    "harsh_verdict": critique.harsh_verdict,
                    "axes": {
                        "groove_pocket": critique.groove_pocket,
                        "transformation_originality": critique.transformation_originality,
                        "mix_artifact_audit": critique.mix_artifact_audit,
                        "arrangement_energy_arc": critique.arrangement_energy_arc,
                        "dj_playability": critique.dj_playability,
                    },
                    "weak_section_start_sec": critique.weak_section_start_sec,
                    "weak_section_end_sec": critique.weak_section_end_sec,
                    "mutations_next": critique.mutations.to_dict(),
                    "scorer_source": critique.scorer_source,
                    "taste_affinity_score": critique.taste_affinity_score,
                    "clap2_scorer_mode": outcome.clap2_scorer_mode,
                    "clap2_tunejury_score": outcome.clap2_tunejury_score,
                    "clap2_text_sim": outcome.clap2_text_sim,
                    "drive_dub_mp3_link": outcome.drive_dub_mp3_link,
                    "drive_acapella_mp3_link": outcome.drive_acapella_mp3_link,
                    "drive_stems_pack_link": outcome.drive_stems_pack_link,
                }
                if active_abc_res is not None:
                    attempt_record["abc_remix"] = {
                        "strategy": abc_strategy,
                        "seed": abc_seed,
                        "core_similarity": abc_core_similarity,
                        "reharmonize_mode": abc_reharmonize_mode,
                        "recommended_max_duration": active_abc_res.recommended_max_duration,
                        "similarity_report": active_abc_res.similarity_report.to_dict(),
                    }
                raw_groove_diag = (
                    critique.diagnostics.get("groove_diagnostic")
                    if isinstance(critique.diagnostics, Mapping)
                    else None
                )
                if isinstance(raw_groove_diag, Mapping):
                    attempt_record["groove_diagnostic"] = {
                        "is_on_target": bool(raw_groove_diag.get("is_on_target", True)),
                        "groove_match_score": raw_groove_diag.get("groove_match_score"),
                        "uniqueness_signature_score": raw_groove_diag.get(
                            "uniqueness_signature_score"
                        ),
                        "why_not_on_target_summary": str(
                            raw_groove_diag.get("why_not_on_target_summary") or ""
                        )[:320],
                        "diagnosed_symptoms": [
                            str(g.get("symptom") or "")
                            for g in (raw_groove_diag.get("diagnosed_gaps") or [])
                            if isinstance(g, Mapping) and str(g.get("symptom") or "").strip()
                        ],
                    }
                attempts_log.append(attempt_record)

                if critique.passed:
                    track_status = "shortlisted"
                    shortlist_links = _upload_winner_to_shortlist(
                        resolved_drive_client,
                        aiff_path=outcome.aiff_path,
                        mp3_path=outcome.mp3_path,
                        dub_mp3_path=outcome.dub_mp3_path,
                        track_stem=Path(display_filename).stem,
                        genre=config.target_genre,
                        attempt_num=attempt_num,
                        rights_confirmed=config.rights_attestation_confirmed,
                    )
                    gd_map = raw_groove_diag if isinstance(raw_groove_diag, Mapping) else {}
                    had_groove_auto_heal = any(
                        isinstance(prev, Mapping) and bool(prev.get("groove_auto_fix_applied"))
                        for prev in attempts_log
                    )
                    shortlist_winners.append(
                        {
                            "job_id": outcome.job_id,
                            "filename": display_filename,
                            "target_genre": config.target_genre,
                            "engine": outcome.engine_used or config.engine,
                            "lora_adapter_name": config.lora_adapter_name,
                            "vocal_mode": active_vocal_mode,
                            "melodic_density": active_melodic_density,
                            "attempt": attempt_num,
                            "overall_score": critique.overall_score,
                            "axes": attempt_record["axes"],
                            "harsh_verdict": critique.harsh_verdict,
                            "groove_match_score": gd_map.get("groove_match_score"),
                            "uniqueness_signature_score": gd_map.get("uniqueness_signature_score"),
                            "groove_on_target": gd_map.get("is_on_target"),
                            "groove_summary": str(gd_map.get("why_not_on_target_summary") or "")[
                                :280
                            ],
                            "groove_auto_healed": had_groove_auto_heal,
                            "remix_strength": remix_strength,
                            "clap2_scorer_mode": outcome.clap2_scorer_mode,
                            "clap2_tunejury_score": outcome.clap2_tunejury_score,
                            "drive_aiff_link": outcome.drive_aiff_link,
                            "drive_mp3_link": outcome.drive_mp3_link,
                            "drive_dub_mp3_link": outcome.drive_dub_mp3_link,
                            "drive_acapella_mp3_link": outcome.drive_acapella_mp3_link,
                            "drive_stems_pack_link": outcome.drive_stems_pack_link,
                            **shortlist_links,
                        }
                    )
                    with contextlib.suppress(Exception):
                        winner_sig: dict[str, float] = {}
                        sig_audio_path = (
                            outcome.aiff_path
                            if (outcome.aiff_path is not None and outcome.aiff_path.is_file())
                            else outcome.audio_path
                        )
                        w_dsp: DSPAnalysisReport | None = outcome.dsp_report
                        if (
                            w_dsp is None
                            and sig_audio_path is not None
                            and sig_audio_path.is_file()
                        ):
                            w_dsp = analyze_track(sig_audio_path)
                        if w_dsp is not None:
                            w_spec = None
                            if sig_audio_path is not None and sig_audio_path.is_file():
                                with contextlib.suppress(Exception):
                                    w_spec = compute_spectral_band_profile(sig_audio_path)
                            winner_sig = extract_dsp_signature(
                                w_dsp,
                                spectral_profile=w_spec,
                                audiobox=(
                                    critique.audiobox_aesthetics.to_dict()
                                    if critique.audiobox_aesthetics is not None
                                    else None
                                ),
                                clap2_anchor_sim=outcome.clap2_anchor_sim,
                            )
                        elif critique.diagnostics:
                            diag = critique.diagnostics
                            winner_sig = extract_dsp_signature(
                                {
                                    "bpm": diag.get("dsp_bpm"),
                                    "integrated_lufs": diag.get("dsp_lufs"),
                                    "crest_factor_db": diag.get("dsp_crest_factor_db"),
                                    "sub_mono_corr": diag.get("dsp_sub_mono_120hz"),
                                }
                            )
                        resolved_taste_store.record_feedback(
                            job_id=outcome.job_id,
                            track_filename=display_filename,
                            verdict="keep",
                            target_genre=config.target_genre,
                            critic_score=critique.overall_score,
                            notes=(f"Autopilot shortlist winner ({critique.overall_score:.2f}/10)"),
                            engine=outcome.engine_used or config.engine,
                            remix_strength=remix_strength,
                            creative_prompt=config.creative_prompt,
                            tags=("autopilot_shortlist", config.target_genre),
                            dsp_signature=winner_sig,
                            lora_adapter_name=config.lora_adapter_name,
                            pre_clean_vocals=pre_clean,
                            stemfx_transfer=stemfx_enabled,
                            quality_mode=config.quality_mode,
                            signal_source="autopilot_shortlist",
                        )
                    break
            finally:
                while attempt_scratch_dirs:
                    shutil.rmtree(attempt_scratch_dirs.pop(), ignore_errors=True)

            # Mutate parameters for the next bounded attempt
            mut = critique.mutations
            pre_clean = pre_clean or mut.pre_clean_vocals
            remix_strength = clamp_remix_strength(mut.remix_strength)
            retake_at_sec = mut.retake_at_sec
            retake_end_sec = mut.retake_end_sec
            chain_mrt3_role = mut.chain_mrt3_role
            if mut.prompt_addendum.strip():
                prompt_parts.append(mut.prompt_addendum.strip())

            # Wave 19: Self-diagnosing Groove DNA auto-fix mutations ("why -> fix")
            raw_gd = (
                critique.diagnostics.get("groove_diagnostic")
                if isinstance(critique.diagnostics, Mapping)
                else None
            )
            if isinstance(raw_gd, Mapping) and not bool(raw_gd.get("is_on_target", True)):
                raw_fix = raw_gd.get("recommended_auto_fix")
                if isinstance(raw_fix, Mapping):
                    applied_fix: dict[str, Any] = {}
                    f_dens = str(raw_fix.get("force_melodic_density") or "").strip().lower()
                    if f_dens and f_dens != active_melodic_density:
                        active_melodic_density = f_dens
                        applied_fix["melodic_density"] = f_dens
                    f_voc = str(raw_fix.get("force_vocal_mode") or "").strip().lower()
                    if f_voc and f_voc != active_vocal_mode:
                        active_vocal_mode = f_voc
                        applied_fix["vocal_mode"] = f_voc
                    rs_delta = float(raw_fix.get("remix_strength_delta") or 0.0)
                    if abs(rs_delta) > 1e-4:
                        remix_strength = clamp_remix_strength(remix_strength + rs_delta)
                        applied_fix["remix_strength"] = remix_strength
                    ls_delta = float(raw_fix.get("lora_scale_delta") or 0.0)
                    if abs(ls_delta) > 1e-4 and config.lora_adapter_name:
                        active_lora_scale = round(
                            max(0.35, min(0.90, active_lora_scale + ls_delta)), 3
                        )
                        applied_fix["lora_scale"] = active_lora_scale
                    fix_prompt = str(raw_fix.get("prompt_addendum") or "").strip()
                    if fix_prompt and fix_prompt not in " | ".join(prompt_parts):
                        prompt_parts.append(fix_prompt)
                        applied_fix["prompt_fix_appended"] = True
                    fix_neg = str(raw_fix.get("negative_addendum") or "").strip()
                    if fix_neg:
                        neg_marker = f"AVOID: {fix_neg}"
                        if neg_marker not in " | ".join(prompt_parts):
                            prompt_parts.append(neg_marker)
                            applied_fix["negative_addendum"] = fix_neg
                    esc_eng = str(raw_fix.get("escalate_engine") or "").strip().lower()
                    if esc_eng and esc_eng != active_engine:
                        active_engine = esc_eng
                        applied_fix["escalate_engine"] = esc_eng
                    if applied_fix:
                        attempt_record["groove_auto_fix_applied"] = applied_fix

            # Wave 23: Veteran Hit-Producer "Fix It Until It Hits" auto-mutations
            producer_fix_notes: list[str] = []
            flag_set = {str(f).strip().lower() for f in critique.hard_red_flags}
            groove_forced_raw = (
                isinstance(attempt_record.get("groove_auto_fix_applied"), Mapping)
                and attempt_record["groove_auto_fix_applied"].get("melodic_density")
                == "percussive_raw"
            )
            if "generic_loop_no_hook" in flag_set or critique.transformation_originality < 7.6:
                if (
                    "generic_loop_no_hook" in flag_set
                    and active_melodic_density == "percussive_raw"
                    and not groove_forced_raw
                ):
                    active_melodic_density = "bass_hook_stabs"
                producer_fix_notes.append(
                    "CRITICAL HOOK FIX: replace generic repetitive loop with ONE unforgettable "
                    "signature earworm centerpiece hook (cheeky bass riff / pitch-bent organ or "
                    "chopped vocal call-and-response), bold negative space, 4-bar human ear-candy "
                    "fills, and a crisp 1-beat silence fakeout before Drop 1 and Drop 2"
                )
            if "fatiguing_digital_harshness" in flag_set:
                producer_fix_notes.append(
                    "PSYCHOACOUSTIC WARMTH FIX: eliminate brittle 2.5-5 kHz digital synth glare; "
                    "use warm analog Neve 100-200 Hz chest punch, silky non-fatiguing highs, and "
                    "3D stereo percussion room depth"
                )
            if "robotic_textbook_intro_or_outro" in flag_set:
                producer_fix_notes.append(
                    "ARRANGEMENT FLOW FIX: ditch sterile 16-bar beat-loop intro; open magnetically "
                    "in 4-8 bars with filtered hook/bass tease and evolve naturally into Drop 1"
                )
            if producer_fix_notes:
                joined_now = " | ".join(prompt_parts)
                added_fixes = [n for n in producer_fix_notes if n not in joined_now]
                if added_fixes:
                    prompt_parts.extend(added_fixes)
                    attempt_record["producer_auto_fix_applied"] = added_fixes

            blocking_surgical_flags = {
                "static_or_white_noise",
                "audio_integrity_failed",
                "timid_remix",
                "sub_phase_collapse",
                "generic_loop_no_hook",
                "fatiguing_digital_harshness",
                "robotic_textbook_intro_or_outro",
            }
            if (
                critique.overall_score >= 7.5
                and mut.retake_at_sec is not None
                and mut.retake_end_sec is not None
                and mut.retake_end_sec > mut.retake_at_sec + 1.0
                and outcome.synth_b2_key
                and not any(f in blocking_surgical_flags for f in critique.hard_red_flags)
            ):
                surgical_source_b2_key = str(outcome.synth_b2_key).strip()
                attempt_record["surgical_repair_next"] = {
                    "from_sec": mut.retake_at_sec,
                    "to_sec": mut.retake_end_sec,
                }
            else:
                surgical_source_b2_key = ""

            # Wave 33: Smart Fast-Sculpt (v1 -> v2) — if Attempt already nailed groove & hook
            # and only lacked polite bass translation (<0.45), run our proven 3-minute zero-resynth
            # Club Sub & Punch stem rebalance instead of throwing away a killer musical record!
            if not smart_sculpt_used and not surgical_source_b2_key:
                sculpt_src_id = str(
                    outcome.drive_aiff_file_id or outcome.drive_mp3_file_id or ""
                ).strip()
                raw_ep = (
                    critique.diagnostics.get("ear_pleasure")
                    if isinstance(critique.diagnostics, Mapping)
                    else None
                )
                bass_trans = (
                    float(raw_ep.get("small_speaker_bass_translation") or 0.0)
                    if isinstance(raw_ep, Mapping)
                    else 0.0
                )
                groove_match = (
                    float(raw_gd.get("groove_match_score") or critique.groove_pocket)
                    if isinstance(raw_gd, Mapping)
                    else float(critique.groove_pocket)
                )
                if sculpt_src_id and bass_trans > 0.0:
                    fast_sculpt_rec = should_fast_sculpt_instead_of_resynth(
                        overall_score=critique.overall_score,
                        groove_match_score=groove_match,
                        small_speaker_bass_translation=bass_trans,
                        hard_red_flags=critique.hard_red_flags,
                    )
                    if fast_sculpt_rec is not None:
                        smart_sculpt_plan_next = fast_sculpt_rec
                        smart_sculpt_drive_id_next = sculpt_src_id
                        smart_sculpt_parent_job_next = outcome.job_id
                        attempt_record["smart_fast_sculpt_next"] = {
                            "preset": "club_sub_punch",
                            "sculpt_action": fast_sculpt_rec.sculpt_action,
                            "parent_job_id": outcome.job_id,
                            "stem_gains_db": dict(fast_sculpt_rec.stem_gains_db),
                            "bass_translation_before": round(bass_trans, 4),
                        }

            # $0-GPU ABC mutation when Critic flags timid_remix (clap2_anchor_sim > 0.94)
            if base_abc and "timid_remix" in critique.hard_red_flags:
                abc_seed = abc_seed + 17 + attempt_num * 13
                abc_core_similarity = max(0.05, round(abc_core_similarity - 0.15, 2))
                abc_reharmonize_mode = "functional_reharm"
                if abc_core_similarity <= 0.15:
                    abc_strategy = "auto_contrast"
                attempt_record["abc_mutated_for_next"] = {
                    "next_seed": abc_seed,
                    "next_core_similarity": abc_core_similarity,
                    "next_reharmonize_mode": abc_reharmonize_mode,
                    "next_strategy": abc_strategy,
                    "extra_gpu_cost_usd": 0.0,
                }

        tracks_report.append(
            {
                "filename": display_filename,
                "target_genre": config.target_genre,
                "status": track_status,
                "best_score": round(best_score, 2),
                "attempts": attempts_log,
            }
        )

    if halt_reason is None and len(shortlist_winners) < len(input_tracks):
        session_status = "partial" if shortlist_winners else "completed"

    updated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    refreshed_learned = resolved_taste_store.get_learned_profile()
    digest: dict[str, Any] = {
        "schema_version": "1.0",
        "session_id": session_id,
        "started_utc": started_utc,
        "updated_utc": updated_utc,
        "status": session_status,
        "halt_reason": halt_reason,
        "target_genre": config.target_genre,
        "engine": config.engine,
        "strict_neural": bool(config.strict_neural),
        "pass_score_threshold": round(pass_threshold, 2),
        "target_tracks": target_tracks,
        "max_attempts": max_attempts,
        "session_budget_cap_usd": round(budget_cap, 2),
        "session_spend_usd": round(session_spend_usd, 4),
        "modal_monthly_spend_usd": round(mtd_modal_spend + session_spend_usd, 4),
        "modal_soft_cap_usd": round(modal_soft_cap, 2),
        "taste_context_summary": taste_context,
        "learned_taste_summary": refreshed_learned.to_dict(),
        "shortlist_winners": shortlist_winners,
        "tracks": tracks_report,
    }

    config.digest_path.parent.mkdir(parents=True, exist_ok=True)
    config.digest_path.write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")

    _update_studio_telemetry_files(
        digest=digest,
        summary_path=config.summary_path,
        latest_status_path=config.latest_status_path,
        run_history_path=config.run_history_path,
    )

    return AutopilotSessionResult(
        session_id=session_id,
        status=session_status,
        halt_reason=halt_reason,
        digest=digest,
        digest_path=config.digest_path,
        summary_path=config.summary_path,
        shortlist_winners=shortlist_winners,
    )


def _parse_bool(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `python -m packages.orchestrator.autopilot_producer ...`."""
    profile = load_producer_taste_profile()
    parser = argparse.ArgumentParser(description="Audio-swarm Bounded Autopilot Producer CLI")
    parser.add_argument(
        "--filename",
        default="",
        help=(
            "Optional input track filename(s) in Drive /Input (comma-separated, up to 3 tracks). "
            "Leave empty for zero-input Create Original sessions."
        ),
    )
    parser.add_argument(
        "--genre",
        default="uk_garage",
        choices=["uk_garage", "speed_garage", "bassline", "tech_house"],
    )
    parser.add_argument(
        "--engine",
        default="ace_step_15_xl",
        choices=list(SYNTH_ENGINE_CHOICES),
    )
    parser.add_argument("--target-tracks", type=int, default=profile.default_target_tracks)
    parser.add_argument("--max-attempts", type=int, default=profile.default_max_attempts)
    parser.add_argument("--pass-score-threshold", type=float, default=profile.pass_score_threshold)
    parser.add_argument(
        "--session-budget-cap-usd",
        type=float,
        default=profile.default_session_budget_cap_usd,
    )
    parser.add_argument("--creative-prompt", default="")
    parser.add_argument("--strict-neural", default="true")
    parser.add_argument("--rights-confirmed", default="false")
    parser.add_argument("--private-unreleased", default="false")
    parser.add_argument("--reference-cluster-json", default="[]")
    parser.add_argument("--load-palette-id", default="")
    parser.add_argument("--lora-adapter-name", default="")
    parser.add_argument("--lora-scale", type=float, default=0.75)
    parser.add_argument("--extra-options-json", default="{}")
    parser.add_argument("--digest-path", default=str(DEFAULT_AUTOPILOT_DIGEST_PATH))
    parser.add_argument("--summary-path", default="SUMMARY.md")
    parser.add_argument("--latest-status-path", default=str(DEFAULT_LATEST_STATUS_PATH))
    parser.add_argument("--run-history-path", default=str(DEFAULT_RUN_HISTORY_PATH))
    parser.add_argument("--taste-memory-path", default=str(DEFAULT_TASTE_MEMORY_JSON_PATH))

    args = parser.parse_args(list(argv) if argv is not None else None)
    filenames = tuple(tok.strip() for tok in str(args.filename or "").split(",") if tok.strip())

    extra: dict[str, Any] = {}
    with contextlib.suppress(ValueError):
        parsed_extra = json.loads(str(args.extra_options_json or "{}"))
        if isinstance(parsed_extra, dict):
            extra = parsed_extra

    raw_strategy = str(extra.get("abc_contour_strategy", "core_preserving")).strip()
    abc_strategy: ContourStrategy = (
        raw_strategy if raw_strategy in CONTOUR_STRATEGIES else "core_preserving"
    )
    raw_reharm = str(extra.get("abc_reharmonize_mode", "keep_chords")).strip()
    abc_reharm: ReharmonizeMode = raw_reharm if raw_reharm in REHARMONIZE_MODES else "keep_chords"
    raw_ins = str(extra.get("abc_ins_track_mode", "clear_to_rests")).strip()
    abc_ins: InsTrackMode = raw_ins if raw_ins in INS_TRACK_MODES else "clear_to_rests"

    raw_target_bpm = extra.get("target_bpm")
    parsed_target_bpm: float | None = None
    if raw_target_bpm is not None and str(raw_target_bpm).strip():
        with contextlib.suppress(TypeError, ValueError):
            bpm_cand = float(raw_target_bpm)
            if 60.0 <= bpm_cand <= 200.0:
                parsed_target_bpm = bpm_cand

    cfg = AutopilotSessionConfig(
        filenames=filenames,
        target_genre=args.genre,
        engine=args.engine,
        target_tracks=int(args.target_tracks),
        max_attempts=int(args.max_attempts),
        pass_score_threshold=float(args.pass_score_threshold),
        session_budget_cap_usd=float(args.session_budget_cap_usd),
        strict_neural=_parse_bool(args.strict_neural),
        rights_attestation_confirmed=_parse_bool(args.rights_confirmed),
        is_private_unreleased=_parse_bool(args.private_unreleased),
        creative_prompt=str(args.creative_prompt),
        reference_cluster_json=str(
            extra.get("reference_cluster_json", args.reference_cluster_json)
        ),
        load_palette_id=str(extra.get("load_palette_id", args.load_palette_id)),
        lora_adapter_name=str(
            extra.get("lora_adapter_name")
            or extra.get("lora_adapter")
            or args.lora_adapter_name
            or ""
        ).strip(),
        lora_scale=float(extra.get("lora_scale", args.lora_scale)),
        pre_clean_vocals=_parse_bool(extra.get("pre_clean_vocals", False)),
        quality_mode=str(extra.get("quality_mode", "studio")),
        stemfx_transfer=_parse_bool(extra.get("stemfx_transfer", False)),
        club_humanizer=(
            _parse_bool(extra["club_humanizer"])
            if "club_humanizer" in extra
            and extra["club_humanizer"] is not None
            and str(extra["club_humanizer"]).strip() != ""
            else None
        ),
        club_humanize_stems=_parse_bool(extra.get("club_humanize_stems", False)),
        dj_extended_mix=(
            _parse_bool(extra["dj_extended_mix"])
            if "dj_extended_mix" in extra
            and extra["dj_extended_mix"] is not None
            and str(extra["dj_extended_mix"]).strip() != ""
            else bool(
                str(
                    extra.get("lora_adapter_name")
                    or extra.get("lora_adapter")
                    or args.lora_adapter_name
                    or ""
                ).strip()
            )
        ),
        vocal_mode=str(extra.get("vocal_mode", "auto") or "auto").strip().lower(),
        melodic_density=str(extra.get("melodic_density", "auto") or "auto").strip().lower(),
        target_bpm=parsed_target_bpm,
        abc_score=str(extra.get("abc_score", "")),
        abc_contour_strategy=abc_strategy,
        abc_core_similarity=float(extra.get("abc_core_similarity", 0.30)),
        abc_variation_strength=float(extra.get("abc_variation_strength", 0.65)),
        abc_rhythm_jitter=float(extra.get("abc_rhythm_jitter", 0.00)),
        abc_reharmonize_mode=abc_reharm,
        abc_ins_track_mode=abc_ins,
        abc_seed=int(extra.get("abc_seed", 42)),
        summary_path=Path(str(args.summary_path)),
        digest_path=Path(str(args.digest_path)),
        latest_status_path=Path(str(args.latest_status_path)),
        run_history_path=Path(str(args.run_history_path)),
        taste_memory_path=Path(str(args.taste_memory_path)),
    )

    try:
        result = run_autopilot_session(cfg, profile=profile)
    except Exception as exc:
        print(f"Autopilot session failed: {sanitize_error_message(exc)}", file=sys.stderr)
        return 1

    print(
        f"Autopilot session {result.session_id}: status={result.status} "
        f"winners={len(result.shortlist_winners)}/{result.digest['target_tracks']} "
        f"spend=${result.digest['session_spend_usd']:.2f}"
    )
    if result.halt_reason:
        print(f"Autopilot halt_reason: {result.halt_reason}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
