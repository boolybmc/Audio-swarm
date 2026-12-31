"""End-to-end orchestrator entrypoint wiring router, Hive Mind, Drive BYOS, and LangGraph."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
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
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.agents import (
    CalibratedThreeGateCritic,
    GeminiAudioCritic,
    GoogleGenAIAudioCritic,
    SwarmDependencies,
    resolve_gemini_audio_critic_model,
    run_swarm_pipeline,
)
from packages.club_midside_master import (
    MasteringConfig,
    build_dj_extended_club_mix,
    grid_lock_stem,
    humanize_club_mix_2bus,
    humanize_club_stems_mixdown,
    master_for_club,
    run_club_mastering_chain,
)
from packages.contracts import (
    CriticVerdict,
    DJMetadataPlan,
    DSPAnalysisReport,
    GenreRecipe,
    JobTicket,
    SynthesisEngine,
    TargetGenre,
    TrackManifest,
)
from packages.hive_mind import HiveMindStore, load_seed_recipes
from packages.mcp_dj_metadata_bridge import DJMetadataBridgeMCPServer, write_dj_metadata_tags
from packages.mcp_dsp_analyzer import (
    analyze_track,
    extract_beatgrid_and_hotcues,
    load_stereo_audio,
    to_mono,
)
from packages.mcp_gdrive_byos import (
    B2Config,
    B2StagingClient,
    GDriveBYOSMCPServer,
    GoogleDriveBYOSClient,
    ScratchWorkspace,
    enforce_rights_attestation,
)
from packages.mcp_gdrive_byos.b2_staging import (
    DEFAULT_MODAL_STAGING_VOLUME,
    sanitize_b2_key_segment,
)
from packages.mcp_neural_synth import (
    ConditioningPayload,
    LyriaBillingRequiredError,
    NeuralSynthMCPServer,
    SynthExecutionResult,
    compile_synthesis_conditioning,
    synthesize_with_lyria,
)
from packages.mcp_tutorial_vision import (
    GoogleGenAIVideoClient,
    TutorialVisionExtractor,
    resolve_gemini_api_key,
    resolve_gemini_vision_model,
    validate_youtube_url,
)
from packages.orchestrator.abc_remixer import (
    CONTOUR_STRATEGIES,
    INS_TRACK_MODES,
    REHARMONIZE_MODES,
    ABCRemixResult,
    ContourStrategy,
    InsTrackMode,
    ReharmonizeMode,
    extract_abc_from_text,
    remix_abc_score,
)
from packages.orchestrator.cluster_analyzer import (
    SoundClusterAnalysis,
    analyze_sound_cluster,
    apply_cluster_matchering,
    compute_spectral_band_profile,
    parse_reference_cluster_json,
    score_cluster_match,
)
from packages.orchestrator.crate_dna import (
    DEFAULT_CRATE_DNA_PATH,
    CrateDNAProfile,
    calibrate_crate_dna_from_drive,
    compute_perceptual_eq_profile,
    load_crate_dna,
    save_crate_dna,
)
from packages.orchestrator.palette_store import (
    DEFAULT_PALETTES_JSON_PATH,
    SoundPaletteStore,
)
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.remix_from_scratch import (
    detect_source_downbeat_offset_sec,
    extract_source_song_dna,
    marry_acapella_to_scratch_instrumental,
)
from packages.orchestrator.router import (
    ComputeQuotaState,
    RouteDecision,
    WorkloadType,
    ZeroDollarComputeRouter,
    apply_route_to_ticket,
)
from packages.orchestrator.song_sculptor import (
    SongSculptPlan,
    compile_sculpt_plan,
    parse_stem_gains_db,
    record_song_version_lineage,
)
from packages.orchestrator.songwriter_planner import SongwriterPlan, plan_song_blueprint
from packages.orchestrator.taste_learner import (
    DEFAULT_LEARNED_PROFILE_PATH,
    LearnedProducerProfile,
    extract_dsp_signature,
    load_learned_taste_profile,
    score_candidate_taste_affinity,
)
from packages.orchestrator.taste_memory import (
    TasteMemoryStore,
    load_producer_taste_profile,
)
from packages.workers import (
    MODAL_APP_NAME,
    MODAL_INPAINT_FUNCTION_NAME,
    MODAL_ROFORMER_FUNCTION_NAME,
    MODAL_SYNTH_FUNCTION_NAME,
    ModalWorkerConfig,
    StrictNeuralExecutionError,
    build_manual_colab_bundle,
    load_modal_credentials_from_env,
    load_modal_policy,
    render_symbolic_club_arrangement,
    validate_modal_config,
)
from packages.workers.dettato_midi import transcribe_audio_to_multitrack_midi
from packages.workers.modal_worker import (
    MODAL_CLAP2_EMBED_FUNCTION_NAME,
    MODAL_CLAP2_FUNCTION_NAME,
)
from packages.workers.stemfx_bridge import (
    apply_stemfx_transfer,
    restore_full_mix_universr,
    restore_vocal_stem_lavasr,
)

QUALITY_MODE_PRESETS: dict[str, tuple[int, int]] = {
    "fast": (1, 8),
    "studio": (3, 10),
    "master": (4, 12),
}

_ENGINE_QUALITY_STEPS: dict[str, dict[str, int]] = {
    "ace_step_15_xl_sft": {"fast": 40, "studio": 50, "master": 56},
    "ace_step_15_xl_base": {"fast": 40, "studio": 50, "master": 56},
    "humaneness_jukebox_12": {"fast": 40, "studio": 52, "master": 56},
    "ace_step_15_xl": {"fast": 8, "studio": 10, "master": 12},
}


def _resolve_quality_mode(raw: str | None) -> tuple[str, int, int]:
    """Return `(normalized_mode, num_candidates, inference_steps)`."""
    cleaned = (raw or "fast").strip().lower()
    if cleaned not in QUALITY_MODE_PRESETS:
        cleaned = "fast"
    cands, steps = QUALITY_MODE_PRESETS[cleaned]
    return cleaned, cands, steps


def maybe_run_v3_daw_resynth(
    stems: Mapping[str, Path],
    output_dir: Path,
    *,
    bpm: float,
    enable_v3_daw_resynth: bool = False,
    oneshots_dir: Path | None = None,
    use_reaper: bool = False,
) -> Any | None:
    """Optional default-OFF hook invoking BOOLY AUDIO v3 DAW resynthesis after stem separation."""
    if not enable_v3_daw_resynth:
        return None
    valid_stems = {role: path for role, path in stems.items() if path.is_file()}
    if not valid_stems:
        return None

    from packages.daw_engine import run_v3_daw_resynth

    staged_dir = Path(tempfile.mkdtemp(prefix="booly_v3_stems_"))
    try:
        for role, src in valid_stems.items():
            shutil.copy2(src, staged_dir / f"{role}.wav")
        return run_v3_daw_resynth(
            stems_dir=staged_dir,
            output_dir=output_dir,
            bpm=float(bpm),
            oneshots_dir=oneshots_dir,
            use_reaper=use_reaper,
        )
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)


def _resolve_engine_inference_steps(engine: str, quality_mode: str) -> int:
    """Return engine-specific diffusion steps so XL/Jukebox never drop to Turbo 8-12."""
    norm_mode = (quality_mode or "fast").strip().lower()
    if norm_mode not in QUALITY_MODE_PRESETS:
        norm_mode = "fast"
    per_engine = _ENGINE_QUALITY_STEPS.get((engine or "").strip().lower())
    if per_engine is not None:
        return per_engine[norm_mode]
    return QUALITY_MODE_PRESETS[norm_mode][1]


_SECRET_ENV_KEYS: tuple[str, ...] = (
    "NEON_DATABASE_URL",
    "DATABASE_URL",
    "B2_KEY_ID",
    "B2_ACCESS_KEY_ID",
    "B2_APP_KEY",
    "B2_APPLICATION_KEY",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GDRIVE_CLIENT_ID",
    "GDRIVE_CLIENT_SECRET",
    "GDRIVE_REFRESH_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "CF_ACCESS_CLIENT_SECRET",
)
_DRIVE_FILE_URL_RE = re.compile(r"/file/d/([A-Za-z0-9_-]+)")
_URL_CRED_RE = re.compile(r"(://[^:\s/@]+:)([^@\s/]+)(@)")
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)([A-Za-z0-9._~+/=-]+)", re.IGNORECASE)
_SENSITIVE_PARAM_RE = re.compile(
    r"((?:refresh_token|client_secret|api_key|key|token|password|secret)=)([^&\s'\"]+)",
    re.IGNORECASE,
)
DEFAULT_MODAL_REMOTE_TIMEOUT_SEC: float = 480.0
SynthEngineChoice = Literal[
    "ace_music_v1_flash",
    "lyria_4",
    "lyria_35",
    "magenta_rt3_layer",
    "symbolic_music_skill",
    "ace_step_15_xl",
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "humaneness_jukebox_12",
    "dsp_master_only",
    "stem_lab_roformer",
    "stable_audio_3_inpaint",
]
DEFAULT_SYNTH_ENGINE: SynthEngineChoice = "ace_music_v1_flash"
SYNTH_ENGINE_CHOICES: tuple[SynthEngineChoice, ...] = (
    "ace_music_v1_flash",
    "lyria_4",
    "lyria_35",
    "magenta_rt3_layer",
    "symbolic_music_skill",
    "ace_step_15_xl",
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "humaneness_jukebox_12",
    "dsp_master_only",
    "stem_lab_roformer",
    "stable_audio_3_inpaint",
)
DEFAULT_LATEST_STATUS_PATH = Path("docs/latest_status.json")
DEFAULT_RUN_HISTORY_PATH = Path("docs/run_history.json")
MAX_RUN_HISTORY_ENTRIES = 15
_DSP_MASTER_ONLY_TARGET_LUFS = -8.9
_DSP_MASTER_ONLY_CEILING_DBTP = -1.0
_ZERO_INPUT_CREATE_ENGINES: frozenset[str] = frozenset(
    {
        "ace_music_v1_flash",
        "lyria_4",
        "lyria_35",
        "ace_step_15_xl",
        "ace_step_15_xl_sft",
        "ace_step_15_xl_base",
        "humaneness_jukebox_12",
        "symbolic_music_skill",
    }
)
_CLUB_HUMANIZER_DEFAULT_ENGINES: frozenset[str] = frozenset(
    {
        "ace_step_15_xl",
        "ace_step_15_xl_sft",
        "ace_step_15_xl_base",
        "humaneness_jukebox_12",
        "ace_music_v1_flash",
        "lyria_4",
        "lyria_35",
        "magenta_rt3_layer",
        "stable_audio_3_inpaint",
    }
)
_ZERO_INPUT_GENRE_DEFAULTS: dict[str, tuple[float, float]] = {
    "uk_garage": (132.0, 58.0),
    "speed_garage": (136.0, 56.0),
    "bassline": (138.0, 54.0),
    "tech_house": (128.0, 52.0),
}


def _is_zero_input_create_request(
    *,
    engine: str,
    filename: str,
    main_drive_file_id: str,
    studio_mode: str,
) -> bool:
    """Return True when the job should generate an original track without any Drive /Input file."""
    if engine not in _ZERO_INPUT_CREATE_ENGINES:
        return False
    if main_drive_file_id.strip():
        return False
    cleaned_mode = (studio_mode or "").strip().lower()
    cleaned_name = (filename or "").strip()
    return (
        cleaned_mode == "create"
        or not cleaned_name
        or cleaned_name.upper() == "__CREATE_ORIGINAL__"
    )


def _build_zero_input_dsp_report(genre: TargetGenre) -> DSPAnalysisReport:
    """Create a genre-calibrated baseline DSP report for pure text-to-music Create Original."""
    bpm, swing = _ZERO_INPUT_GENRE_DEFAULTS.get(genre, (132.0, 56.0))
    beat_interval = 60.0 / bpm
    return DSPAnalysisReport(
        bpm=bpm,
        bpm_confidence=0.98,
        downbeat_sec=0.0,
        beat_grid_sec=[round(i * beat_interval, 4) for i in range(16)],
        key_camelot="8A",
        key_musical="A minor",
        swing_ratio_pct=swing,
        integrated_lufs=-9.0,
        true_peak_dbtp=-1.0,
        crest_factor_db=8.0,
        sub_mono_correlation_120hz=0.99,
    )


def _parse_optional_nonneg_sec(raw: float | int | str | None, *, field_name: str) -> float | None:
    """Parse optional non-negative timestamp in seconds (`inpaint_start_sec`/`inpaint_end_sec`)."""
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        parsed = float(cleaned)
    else:
        parsed = float(raw)
    if parsed < 0.0:
        raise ValueError(f"{field_name} must be >= 0.0 seconds")
    return round(parsed, 3)


def _resolve_palettes_json_path(
    summary_path: Path,
    palettes_json_path: Path | None = None,
) -> Path:
    if palettes_json_path is not None:
        return palettes_json_path
    if summary_path == Path("SUMMARY.md"):
        return DEFAULT_PALETTES_JSON_PATH
    return summary_path.parent / "docs" / "sound_palettes.json"


def _parse_optional_retake_sec(raw: float | int | str | None) -> float | None:
    """Parse optional `--retake-at-sec` into a positive float (seconds) or None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        parsed = float(cleaned)
    else:
        parsed = float(raw)
    if parsed <= 0.0:
        raise ValueError("retake_at_sec must be strictly greater than 0.0 seconds")
    return round(parsed, 3)


def _parse_clamped_float(
    raw: float | int | str | None,
    *,
    default: float,
    min_value: float,
    max_value: float,
) -> float:
    """Parse optional float string/number and clamp cleanly to [min_value, max_value]."""
    if raw is None:
        return default
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return default
        parsed = float(cleaned)
    else:
        parsed = float(raw)
    if not np.isfinite(parsed):
        return default
    return round(max(min_value, min(max_value, parsed)), 3)


def build_neural_execution_telemetry(
    *,
    mode: Literal["neural", "dsp_only", "fallback"],
    is_fallback: bool,
    checkpoint: str = "",
    fallback_reason: str | None = None,
    remix_strength: float = 0.65,
    lora_adapter_name: str | None = None,
) -> dict[str, Any]:
    """Build honest `neural_execution` telemetry payload for `SUMMARY.md` & `latest_status.json`."""
    cleaned_lora = (lora_adapter_name or "").strip() or None
    return {
        "mode": mode,
        "is_fallback": bool(is_fallback),
        "checkpoint": str(checkpoint or ""),
        "fallback_reason": (fallback_reason.strip() if fallback_reason else None),
        "remix_strength": round(float(remix_strength), 3),
        "lora_adapter_name": cleaned_lora,
    }


def compute_free_tier_telemetry(
    runs: Sequence[Mapping[str, Any]],
    *,
    staging_provider: str = "backblaze_b2",
    modal_soft_cap_usd: float = 28.0,
    reference_utc: str | None = None,
) -> dict[str, Any]:
    """Aggregate month-to-date $0/month free-tier estimates from `docs/run_history.json`."""
    ref_ts = reference_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    month_prefix = ref_ts[:7]

    modal_est_spend = 0.0
    runs_mtd = 0
    staged_mb_mtd = 0.0
    egress_mb_mtd = 0.0
    egress_warn = False

    # Modal L4 nominal credit rate (~$0.80/hr = $0.000222/sec against $30/mo free credit)
    l4_usd_per_sec = 0.80 / 3600.0

    for run in runs:
        ts = str(run.get("updated_utc") or "")
        if ts and not ts.startswith(month_prefix):
            continue
        runs_mtd += 1
        est_cost = float(run.get("estimated_cost_usd") or 0.0)
        ns = run.get("neural_synthesis") or {}
        if isinstance(ns, Mapping) and str(ns.get("status") or "") == "completed":
            elapsed_s = float(ns.get("elapsed_sec") or 0.0)
            if elapsed_s > 0.0 and str(run.get("compute_tier") or "").startswith("modal_"):
                est_cost = max(est_cost, elapsed_s * l4_usd_per_sec)
        modal_est_spend += max(0.0, est_cost)

        b2_guard = run.get("b2_egress_guard") or {}
        if isinstance(b2_guard, Mapping):
            staged_mb_mtd += max(0.0, float(b2_guard.get("staged_mb_this_run") or 0.0))
            egress_mb_mtd += max(0.0, float(b2_guard.get("egress_mb_this_run") or 0.0))
            if str(b2_guard.get("status") or "") == "warn":
                egress_warn = True

    if staging_provider in ("cloudflare_r2", "modal_volume"):
        b2_egress_warning = False
    else:
        b2_egress_warning = egress_warn or (
            staged_mb_mtd > 0.0 and egress_mb_mtd > staged_mb_mtd * 2.5
        )

    return {
        "month_utc": month_prefix,
        "modal_est_spend_usd": round(modal_est_spend, 4),
        "modal_soft_cap_usd": round(float(modal_soft_cap_usd), 2),
        "github_actions_runs_mtd": runs_mtd,
        "b2_staged_mb_mtd": round(staged_mb_mtd, 3),
        "b2_egress_mb_mtd": round(egress_mb_mtd, 3),
        "b2_egress_warning": b2_egress_warning,
        "staging_provider": staging_provider,
    }


def _build_b2_egress_guard(
    *,
    staged_bytes: int = 0,
    egress_bytes: int = 0,
    staging_provider: str = "backblaze_b2",
) -> dict[str, Any]:
    """Build lightweight staging free-tier egress guard telemetry for `latest_status.json`."""
    staged = max(0, int(staged_bytes))
    egress = max(0, int(egress_bytes))
    ratio = round(float(egress) / float(staged), 3) if staged > 0 else 0.0
    if staging_provider == "cloudflare_r2":
        status = "ok"
        rule = "cloudflare_r2_zero_egress"
    elif staging_provider == "modal_volume":
        status = "ok"
        rule = "modal_volume_v2_zero_egress"
    else:
        status = "warn" if staged > 0 and ratio > 2.5 else "ok"
        rule = "3x_stored_data_daily_egress"
    return {
        "staged_bytes_this_run": staged,
        "egress_bytes_this_run": egress,
        "staged_mb_this_run": round(staged / (1024.0 * 1024.0), 3),
        "egress_mb_this_run": round(egress / (1024.0 * 1024.0), 3),
        "egress_to_storage_ratio": ratio,
        "free_tier_rule": rule,
        "staging_provider": staging_provider,
        "status": status,
    }


def _merge_cluster_into_prompt(
    base_prompt: str,
    cluster_analysis: SoundClusterAnalysis | None,
) -> str:
    """Merge Sound Cluster Blueprint + weighted BPM/Key/Swing targets into `creative_prompt`."""
    parts: list[str] = []
    if base_prompt.strip():
        parts.append(base_prompt.strip())
    if cluster_analysis is not None:
        dna = cluster_analysis.cluster_dna
        target_line = (
            f"Sound Cluster Target: {float(dna['target_bpm']):.1f} BPM, "
            f"Key {dna['target_key_camelot']} ({dna.get('target_key_musical', '')}), "
            f"Swing {float(dna['target_swing_ratio']):.1f}%, "
            f"Target Loudness {float(dna['target_lufs']):.1f} LUFS."
        )
        parts.append(target_line)
        if cluster_analysis.blueprint.strip():
            parts.append(f"Cluster Blueprint: {cluster_analysis.blueprint.strip()}")
    return " | ".join(parts)


_GENRE_CLAP2_DESCRIPTORS: dict[str, str] = {
    "uk_garage": (
        "Upbeat modern 4x4 UK garage nu-garage club track with punchy four-on-the-floor kick, "
        "crisp claps on 2 and 4, swung offbeat hi-hats, bubbly FM organ bass, and vocal chops"
    ),
    "speed_garage": (
        "Modern bouncy 4x4 speed garage club dance track with driving four-on-the-floor kick, "
        "swung shuffly hats, elastic bouncy organ-and-sub bassline, and bright vocal chops"
    ),
    "bassline": (
        "Modern musical 4x4 UK bassline club track with driving four-on-the-floor drums, bouncy "
        "rhythmic FM bass hook, crisp percussion, and high-energy dancefloor drops"
    ),
    "tech_house": (
        "Modern minimal tech house club track with tight four-on-the-floor kick, dry claps, "
        "groovy rolling sub bassline, minimal dub stabs, and rhythmic vocal refrain"
    ),
}

_CLAP2_TECH_TOKEN_RE = re.compile(
    r"(?:\b-?\d+(?:\.\d+)?\s*(?:lufs|dbtp|db|hz|khz)\b"
    r"|\b(?:sub_mono|crest_factor|true_peak|sound cluster target|taste context)\b[^.,;|]*)",
    flags=re.IGNORECASE,
)


def build_clap2_music_prompt(
    genre: str,
    *,
    songwriter_caption: str = "",
    creative_prompt: str = "",
    bpm: float | None = None,
) -> str:
    """Build a concise natural-language musical prompt for GPU CLAP2-L audio-text scoring.

    Strips mastering telemetry (`LUFS`, `dBTP`, `crest`, `sub_mono`) and SCAPs block
    headers (`[GLOBAL_METADATA]`, `[VOCAL_DETAILS]`, `[SECTION_ARRANGEMENT_EVOLUTION]`)
    so CLAP2-L scores genuine musical alignment rather than mastering jargon.
    """
    genre_key = (genre or "uk_garage").strip().lower().replace("-", "_").replace(" ", "_")
    genre_label = genre_key.replace("_", " ")

    def _clean(raw: str) -> str:
        text = re.sub(r"\[[^\]]*\]", " ", str(raw or ""))
        text = _CLAP2_TECH_TOKEN_RE.sub(" ", text)
        text = re.sub(r"[|•]+", ", ", text)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"(?:,\s*){2,}", ", ", text)
        return text.strip(" ,;:-.")

    clean_caption = _clean(songwriter_caption)
    clean_creative = _clean(creative_prompt)

    if len(clean_caption) >= 20:
        out = f"{genre_label} electronic dance track: {clean_caption[:220]}"
    elif len(clean_creative) >= 15:
        out = f"{genre_label} electronic dance track: {clean_creative[:220]}"
    else:
        default_desc = _GENRE_CLAP2_DESCRIPTORS.get(
            genre_key,
            f"{genre_label} electronic club dance track with punchy drums, "
            "deep sub bass, and club groove",
        )
        out = default_desc
        if bpm is not None and 80.0 <= float(bpm) <= 180.0:
            out = f"{default_desc} at {float(bpm):.0f} BPM"

    return out[:260].strip()


def resolve_contract_synthesis_engine(engine: SynthEngineChoice) -> SynthesisEngine:
    """Map CLI/UI engine selection to a frozen `packages/contracts` `SynthesisEngine`."""
    if engine in ("ace_music_v1_flash", "ace_step_15_xl_base"):
        return "ace_step_15_xl_base"
    return "ace_step_15_xl_sft"


def resolve_modal_remote_timeout_sec(env: Mapping[str, str] | None = None) -> float:
    """Resolve bounded Modal remote call timeout from `MODAL_REMOTE_TIMEOUT_SEC` (default 480s)."""
    source = env if env is not None else os.environ
    raw = (source.get("MODAL_REMOTE_TIMEOUT_SEC") or "").strip()
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0.0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_MODAL_REMOTE_TIMEOUT_SEC


MODAL_REMOTE_CALL_TIMEOUT_SEC: float = resolve_modal_remote_timeout_sec()


class LiveConfigurationError(RuntimeError):
    """Raised when `--require-live` is set but required live cloud credentials are missing."""


class AudioIntegrityGateError(RuntimeError):
    """Raised when a mastered deliverable fails deterministic anti-static/integrity verification."""


@dataclass(frozen=True)
class LiveReadinessReport:
    """Boolean readiness status for each cloud dependency group (never holds secret values)."""

    drive_ready: bool
    b2_ready: bool
    neon_ready: bool
    gemini_ready: bool
    modal_ready: bool
    missing_drive_vars: tuple[str, ...] = ()
    missing_b2_vars: tuple[str, ...] = ()
    missing_neon_vars: tuple[str, ...] = ()
    missing_gemini_vars: tuple[str, ...] = ()
    missing_modal_vars: tuple[str, ...] = ()
    staging_provider: str = "backblaze_b2"

    @property
    def core_live_ready(self) -> bool:
        return self.drive_ready and self.b2_ready and self.neon_ready

    @property
    def missing_core_vars(self) -> tuple[str, ...]:
        return self.missing_drive_vars + self.missing_b2_vars + self.missing_neon_vars


@dataclass(frozen=True)
class OrchestratorRunResult:
    """Complete result from an orchestrated cloud audio swarm run."""

    ticket: JobTicket
    route_decision: RouteDecision
    summary_markdown: str
    summary_path: Path | None = None
    verdict: CriticVerdict | None = None
    colab_notebook_path: Path | None = None
    latest_status_path: Path | None = None
    run_history_path: Path | None = None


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
        from packages.mcp_dsp_analyzer import audit_audio_integrity

        integrity = audit_audio_integrity(candidate_audio_path)
        if not integrity.passed:
            return 0.0, 0.0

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


def inspect_live_readiness(env: Mapping[str, str] | None = None) -> LiveReadinessReport:
    """Inspect presence of all 11 cloud env vars without ever exposing secret values."""
    source = env if env is not None else os.environ

    missing_drive = tuple(
        key
        for key in ("GDRIVE_CLIENT_ID", "GDRIVE_CLIENT_SECRET", "GDRIVE_REFRESH_TOKEN")
        if not (source.get(key) or "").strip()
    )

    missing_modal = tuple(
        key
        for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
        if not (source.get(key) or "").strip()
    )

    r2_ready = all(
        bool((source.get(key) or "").strip())
        for key in ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME")
    )
    staging_override = (
        (source.get("AUDIO_SWARM_STAGING_PROVIDER") or "modal_volume").strip().lower()
    )
    if r2_ready:
        missing_b2: tuple[str, ...] = ()
        staging_provider = "cloudflare_r2"
    elif len(missing_modal) == 0 and staging_override != "backblaze_b2":
        missing_b2 = ()
        staging_provider = "modal_volume"
    else:
        missing_b2_list: list[str] = []
        if not (source.get("B2_ENDPOINT_URL") or "").strip():
            missing_b2_list.append("B2_ENDPOINT_URL")
        if not (source.get("B2_BUCKET_NAME") or "").strip():
            missing_b2_list.append("B2_BUCKET_NAME")
        if not (source.get("B2_KEY_ID") or source.get("B2_ACCESS_KEY_ID") or "").strip():
            missing_b2_list.append("B2_KEY_ID")
        if not (source.get("B2_APP_KEY") or source.get("B2_APPLICATION_KEY") or "").strip():
            missing_b2_list.append("B2_APP_KEY")
        missing_b2 = tuple(missing_b2_list)
        staging_provider = "backblaze_b2"

    missing_neon = (
        ()
        if (source.get("NEON_DATABASE_URL") or source.get("DATABASE_URL") or "").strip()
        else ("NEON_DATABASE_URL",)
    )
    missing_gemini = (
        ()
        if (source.get("GEMINI_API_KEY") or source.get("GOOGLE_API_KEY") or "").strip()
        else ("GEMINI_API_KEY",)
    )

    return LiveReadinessReport(
        drive_ready=len(missing_drive) == 0,
        b2_ready=len(missing_b2) == 0,
        neon_ready=len(missing_neon) == 0,
        gemini_ready=len(missing_gemini) == 0,
        modal_ready=len(missing_modal) == 0,
        missing_drive_vars=missing_drive,
        missing_b2_vars=missing_b2,
        missing_neon_vars=missing_neon,
        missing_gemini_vars=missing_gemini,
        missing_modal_vars=missing_modal,
        staging_provider=staging_provider,
    )


def format_live_readiness(
    report: LiveReadinessReport,
    *,
    injected_drive: bool = False,
    injected_b2: bool = False,
    injected_neon: bool = False,
) -> str:
    """Format a secret-free diagnostic line showing `set`/`missing` per env var group."""

    def _fmt(name: str, ready: bool, missing: tuple[str, ...]) -> str:
        if ready:
            return f"{name}=set"
        if missing:
            return f"{name}=missing ({', '.join(missing)})"
        return f"{name}=missing"

    parts = [
        _fmt("drive", report.drive_ready or injected_drive, report.missing_drive_vars),
        _fmt("b2", report.b2_ready or injected_b2, report.missing_b2_vars),
        _fmt("neon", report.neon_ready or injected_neon, report.missing_neon_vars),
        _fmt("gemini", report.gemini_ready, report.missing_gemini_vars),
        _fmt("modal", report.modal_ready, report.missing_modal_vars),
    ]
    return ", ".join(parts)


def has_live_cloud_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True when all required Google Drive, Backblaze B2, and Neon env vars are set."""
    return inspect_live_readiness(env).core_live_ready


def _redact_secrets_in_text(
    raw_text: str,
    env: Mapping[str, str] | None = None,
) -> str:
    """Redact any configured secret values, credentials, or auth tokens from text."""
    source = env if env is not None else os.environ
    cleaned = raw_text

    for key in _SECRET_ENV_KEYS:
        secret_val = (source.get(key) or "").strip()
        if len(secret_val) >= 4 and secret_val in cleaned:
            cleaned = cleaned.replace(secret_val, f"<redacted:{key}>")

    cleaned = _URL_CRED_RE.sub(r"\1***\3", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1<redacted>", cleaned)
    cleaned = _SENSITIVE_PARAM_RE.sub(r"\1<redacted>", cleaned)
    return cleaned


def _redact_secrets_recursive(
    value: Any,
    env: Mapping[str, str] | None = None,
) -> Any:
    if isinstance(value, str):
        return _redact_secrets_in_text(value, env)
    if isinstance(value, list):
        return [_redact_secrets_recursive(item, env) for item in value]
    if isinstance(value, dict):
        return {str(k): _redact_secrets_recursive(v, env) for k, v in value.items()}
    return value


def sanitize_error_message(
    exc: BaseException,
    env: Mapping[str, str] | None = None,
) -> str:
    """Format an exception message while redacting any secret values or credential tokens."""
    raw = f"{type(exc).__name__}: {exc}"
    cleaned = _redact_secrets_in_text(" ".join(raw.split()), env)
    if len(cleaned) > 600:
        cleaned = f"{cleaned[:220]} ... {cleaned[-375:]}"
    return cleaned


def _decode_to_48k_stereo_wav(
    source_path: Path,
    converted_wav_path: Path,
) -> tuple[Path, int, float]:
    """Decode `.mp3`, `.wav`, or `.aiff` inputs cleanly to 48 kHz stereo 24-bit PCM WAV."""
    converted_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin is not None:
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
                str(converted_wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
            raise RuntimeError(
                f"ffmpeg failed to decode '{source_path.name}' to 48kHz stereo WAV: {stderr}"
            )
        info = sf.info(str(converted_wav_path))
        return converted_wav_path, int(info.samplerate), max(0.1, float(info.duration))

    # Defensive fallback if ffmpeg is unavailable in a minimal test environment
    if source_path.suffix.lower() == ".mp3":
        raise RuntimeError(
            f"ffmpeg is required to decode MP3 file '{source_path.name}' to 48kHz stereo WAV"
        )
    stereo, sample_rate = load_stereo_audio(source_path)
    sf.write(str(converted_wav_path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    info = sf.info(str(converted_wav_path))
    return converted_wav_path, int(info.samplerate), max(0.1, float(info.duration))


def _encode_tagged_mp3(
    source_audio_path: Path,
    mp3_output_path: Path,
    plan: DJMetadataPlan,
    report: DSPAnalysisReport,
    *,
    hotcues_summary: Sequence[Mapping[str, Any]] | None = None,
    mp3_headroom_trim_db: float = -0.5,
) -> Path | None:
    """Encode a 320 kbps stereo MP3 preview from the master and write Serato/ID3 tags.

    Applies a subtle `-0.50 dB` headroom trim ONLY when `report.true_peak_dbtp > -1.4` so
    `libmp3lame` intersample overshoot never clips past `0.0 dBTP` on CDJs/DACs while keeping
    the 24-bit lossless AIFF master untouched at full club loudness.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return None

    mp3_output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(source_audio_path),
        "-ac",
        "2",
        "-ar",
        "48000",
    ]
    if float(mp3_headroom_trim_db) < 0.0 and float(report.true_peak_dbtp) > -1.4:
        cmd.extend(["-af", f"volume={float(mp3_headroom_trim_db):.2f}dB"])
    cmd.extend(["-c:a", "libmp3lame", "-b:a", "320k", str(mp3_output_path)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not mp3_output_path.is_file():
        return None

    write_dj_metadata_tags(
        mp3_output_path,
        plan,
        downbeat_sec=report.downbeat_sec,
        autogain_db=0.0,
        bpm_lock=True,
        key_musical=report.key_musical,
        hotcues_summary=hotcues_summary,
    )
    return mp3_output_path


def _maybe_auto_rescue_muffled_vocal_stem(
    vocal_wav_path: Path,
    output_wav_path: Path,
    *,
    explicit_enabled: bool = False,
    muffled_hf_ratio_threshold: float = 0.018,
    min_vocal_rms_db: float = -34.0,
) -> tuple[Path, str | None, bool]:
    """Run vocal-stem-only `LavaSR v2` when explicitly enabled or when vocals are muffled.

    Returns `(effective_vocal_path, mode_or_none, auto_triggered)`.
    """
    if not vocal_wav_path.is_file():
        return vocal_wav_path, None, False

    should_run = bool(explicit_enabled)
    auto_triggered = False
    if not should_run:
        from packages.orchestrator.reward_engine import compute_lowpass_dullness_score

        stereo, sr = load_stereo_audio(vocal_wav_path)
        if stereo.size > 0 and sr > 0:
            rms = float(np.sqrt(np.mean(np.square(stereo))))
            rms_db = 20.0 * math.log10(max(rms, 1e-9))
            hf_ratio, _ = compute_lowpass_dullness_score(stereo, int(sr))
            if rms_db > float(min_vocal_rms_db) and hf_ratio < float(muffled_hf_ratio_threshold):
                should_run = True
                auto_triggered = True

    if not should_run:
        return vocal_wav_path, None, False

    lava_res = restore_vocal_stem_lavasr(
        vocal_wav_path,
        output_wav_path,
        stem_role="vocals",
    )
    if lava_res.output_path.is_file():
        return lava_res.output_path, lava_res.mode, auto_triggered
    return vocal_wav_path, None, False


def _parse_hex_rgb(raw_color: str | None) -> tuple[int, int, int]:
    """Parse `#RRGGBB` hex string into `(R, G, B)` ints with club-emerald fallback."""
    cleaned = str(raw_color or "").strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (
                int(cleaned[0:2], 16),
                int(cleaned[2:4], 16),
                int(cleaned[4:6], 16),
            )
        except ValueError:
            pass
    return (16, 185, 129)


def _build_rekordbox_cue_xml(
    track_title: str,
    bpm: float,
    key_musical: str,
    hotcues: Sequence[Mapping[str, Any]],
) -> str:
    """Generate a valid Rekordbox DJ XML containing BeatGrid tempo and color-matched hotcues."""
    root = ET.Element("DJ_PLAYLISTS", Version="1.0.0")
    ET.SubElement(root, "PRODUCT", Name="Audio-swarm", Version="4.0.0", Company="Booly Audio")
    collection = ET.SubElement(root, "COLLECTION", Entries="1")
    safe_bpm = max(60.0, min(200.0, float(bpm or 132.0)))
    track_el = ET.SubElement(
        collection,
        "TRACK",
        TrackID="1",
        Name=str(track_title or "Audio-swarm Master"),
        AverageBpm=f"{safe_bpm:.2f}",
        Tonality=str(key_musical or "A minor"),
    )
    ET.SubElement(
        track_el,
        "TEMPO",
        Inizio="0.000",
        Bpm=f"{safe_bpm:.2f}",
        Metro="4/4",
        Battito="1",
    )
    for idx, cue in enumerate(list(hotcues)[:8]):
        pos_ms = float(cue.get("position_ms", 0) or 0)
        start_sec = max(0.0, pos_ms / 1000.0)
        cue_name = str(cue.get("name") or f"Cue {idx + 1}")
        cue_num = int(cue.get("index", idx)) if cue.get("index") is not None else idx
        r, g, b = _parse_hex_rgb(str(cue.get("color_hex") or cue.get("color") or ""))
        ET.SubElement(
            track_el,
            "POSITION_MARK",
            Name=cue_name,
            Type="0",
            Start=f"{start_sec:.3f}",
            Num=str(max(0, min(7, cue_num))),
            Red=str(r),
            Green=str(g),
            Blue=str(b),
        )
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def _measure_wav_rms_dbfs(wav_path: Path) -> float:
    """Measure RMS level in dBFS of a WAV file cleanly without raising on silence."""
    try:
        data, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if data.size == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
        if rms <= 1e-9:
            return -120.0
        return float(20.0 * math.log10(rms))
    except Exception:
        return -120.0


def _maybe_micro_snap_club_bpm(
    wav_path: Path,
    *,
    output_path: Path,
    target_bpm: float | None,
    max_drift_ratio: float = 0.035,
    min_drift_bpm: float = 0.12,
) -> tuple[Path, float | None, float | None]:
    """R3 micro-snap slight neural tempo drift (<=3.5%) onto exact integer club BPM."""
    if (
        target_bpm is None
        or not wav_path.is_file()
        or shutil.which("rubberband") is None
        or not (85.0 <= float(target_bpm) <= 185.0)
    ):
        return wav_path, None, None
    goal_bpm = float(round(float(target_bpm)))
    try:
        measured = float(analyze_track(wav_path).bpm)
    except Exception:
        return wav_path, None, None
    if measured <= 0.0:
        return wav_path, None, None
    while measured < goal_bpm * 0.72 and measured * 2.0 <= 210.0:
        measured *= 2.0
    while measured > goal_bpm * 1.38 and measured * 0.5 >= 65.0:
        measured *= 0.5
    if not (85.0 <= measured <= 185.0):
        return wav_path, None, None
    drift_bpm = abs(measured - goal_bpm)
    if drift_bpm <= min_drift_bpm or (drift_bpm / goal_bpm) > max_drift_ratio:
        return wav_path, None, None
    try:
        res = grid_lock_stem(
            wav_path,
            output_path,
            source_bpm=measured,
            target_bpm=goal_bpm,
        )
        if res.output_path.is_file():
            return res.output_path, round(measured, 2), round(goal_bpm, 2)
    except Exception:
        return wav_path, None, None
    return wav_path, None, None


def _export_dj_acapella_and_stems_pack(
    *,
    finisher_stems: Mapping[str, Path],
    ws: ScratchWorkspace,
    stem_name: str,
    genre: TargetGenre,
    metadata_plan: DJMetadataPlan,
    dsp_report: DSPAnalysisReport,
    hotcues_summary: Sequence[Mapping[str, Any]],
    manifest: TrackManifest,
    gdrive_server: GDriveBYOSMCPServer,
    export_stems_pack: bool = True,
) -> dict[str, str]:
    """Export zero-extra-GPU DJ Vocal Acapella MP3 and lossless 4-Stem FLAC + Rekordbox ZIP."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not finisher_stems:
        return {}

    exported: dict[str, str] = {}

    # 1. Clean DJ Vocal Acapella MP3 (90 Hz HPF + -12 LUFS / -1 dBTP) when vocal stem is active
    vocals_wav = finisher_stems.get("vocals")
    if vocals_wav is not None and vocals_wav.is_file():
        vocal_rms_dbfs = _measure_wav_rms_dbfs(vocals_wav)
        exported["acapella_vocal_rms_dbfs"] = f"{vocal_rms_dbfs:.2f}"
        if vocal_rms_dbfs > -42.0:
            acapella_remote_name = f"{stem_name}_{genre}_acapella.mp3"
            acapella_mp3_path = ws.path("output", acapella_remote_name)
            acapella_mp3_path.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(vocals_wav),
                    "-af",
                    "highpass=f=90,loudnorm=I=-12:TP=-1.0:LRA=9",
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "320k",
                    str(acapella_mp3_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if proc.returncode == 0 and acapella_mp3_path.is_file():
                write_dj_metadata_tags(
                    acapella_mp3_path,
                    metadata_plan,
                    downbeat_sec=dsp_report.downbeat_sec,
                    autogain_db=0.0,
                    bpm_lock=True,
                    key_musical=dsp_report.key_musical,
                    hotcues_summary=hotcues_summary,
                )
                pub_aca = gdrive_server.publish_output_to_drive(
                    manifest,
                    acapella_mp3_path,
                    remote_name=acapella_remote_name,
                )
                aca_fid = str(pub_aca["file_id"])
                aca_link = str(
                    pub_aca.get("web_view_link")
                    or f"https://drive.google.com/file/d/{aca_fid}/view"
                )
                exported["drive_output_acapella_mp3_filename"] = str(
                    pub_aca.get("name", acapella_remote_name)
                )
                exported["drive_output_acapella_mp3_file_id"] = aca_fid
                exported["drive_output_acapella_mp3_link"] = aca_link

    # 2. Lossless 4-Stem 16-bit 48 kHz FLAC DJ Pack ZIP + serato_hotcues.json + rekordbox_cues.xml
    stem_roles = ("drums", "bass", "vocals", "other")
    present_roles = [
        role for role in stem_roles if role in finisher_stems and finisher_stems[role].is_file()
    ]
    if export_stems_pack and len(present_roles) >= 3:
        flac_dir = ws.root / "stems_pack_flac"
        flac_dir.mkdir(parents=True, exist_ok=True)
        flac_files: dict[str, Path] = {}
        for role in present_roles:
            flac_out = flac_dir / f"{role}.flac"
            fproc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(finisher_stems[role]),
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    "s16",
                    str(flac_out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if fproc.returncode == 0 and flac_out.is_file():
                flac_files[role] = flac_out

        if len(flac_files) >= 3:
            pack_remote_name = f"{stem_name}_{genre}_stems_pack.zip"
            pack_zip_path = ws.path("output", pack_remote_name)
            pack_zip_path.parent.mkdir(parents=True, exist_ok=True)
            rekordbox_xml = _build_rekordbox_cue_xml(
                track_title=f"{stem_name}_{genre}_master",
                bpm=float(dsp_report.bpm),
                key_musical=str(dsp_report.key_musical),
                hotcues=hotcues_summary,
            )
            cues_json = json.dumps(
                {
                    "track_title": f"{stem_name}_{genre}_master",
                    "bpm": round(float(dsp_report.bpm), 2),
                    "key_camelot": str(dsp_report.key_camelot),
                    "key_musical": str(dsp_report.key_musical),
                    "hotcues": [dict(c) for c in hotcues_summary],
                },
                indent=2,
            )
            with zipfile.ZipFile(pack_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
                for role, flac_path in flac_files.items():
                    zf.write(flac_path, arcname=f"{role}.flac")
                zf.writestr("serato_hotcues.json", cues_json)
                zf.writestr("rekordbox_cues.xml", rekordbox_xml)
            if pack_zip_path.is_file():
                pub_pack = gdrive_server.publish_output_to_drive(
                    manifest,
                    pack_zip_path,
                    remote_name=pack_remote_name,
                )
                pack_fid = str(pub_pack["file_id"])
                pack_link = str(
                    pub_pack.get("web_view_link")
                    or f"https://drive.google.com/file/d/{pack_fid}/view"
                )
                exported["drive_output_stems_pack_filename"] = str(
                    pub_pack.get("name", pack_remote_name)
                )
                exported["drive_output_stems_pack_file_id"] = pack_fid
                exported["drive_output_stems_pack_link"] = pack_link

    return exported


def _find_input_track_entry(
    entries: Sequence[Mapping[str, object]],
    filename: str,
) -> Mapping[str, object]:
    """Locate a track in Drive `Audio-swarm/Input` by exact name, case-insensitive name, or URL."""
    target = filename.strip()
    for entry in entries:
        if str(entry.get("name", "")) == target:
            return entry
    target_lower = target.lower()
    for entry in entries:
        if str(entry.get("name", "")).lower() == target_lower:
            return entry

    # Support Drive share URL if accidentally passed instead of plain filename
    url_match = _DRIVE_FILE_URL_RE.search(target)
    if url_match is not None:
        wanted_id = url_match.group(1)
        for entry in entries:
            if str(entry.get("file_id", "")) == wanted_id:
                return entry

    available = [str(e.get("name", "")) for e in entries[:10]]
    preview = ", ".join(available) if available else "none"
    raise FileNotFoundError(
        f"Track '{filename}' not found in Google Drive Audio-swarm/Input "
        f"(found {len(entries)} file(s): {preview})"
    )


def _select_live_genre_recipe(
    genre: TargetGenre,
    analysis: DSPAnalysisReport,
    *,
    hive_mind_store: HiveMindStore | None = None,
    priority_recipes: Sequence[GenreRecipe] = (),
) -> GenreRecipe:
    """Select the best matching `GenreRecipe` from tutorial extractions, Neon, or seeds."""
    for recipe in priority_recipes:
        if recipe.genre == genre:
            return recipe

    if hive_mind_store is not None:
        query_embedding = [
            analysis.bpm / 140.0,
            analysis.swing_ratio_pct / 75.0,
            abs(analysis.integrated_lufs) / 20.0,
        ]
        try:
            matches = hive_mind_store.search_similar_recipes(
                query_embedding,
                genre=genre,
                limit=1,
            )
            if matches:
                return matches[0][0]
        except Exception:
            pass

    seed_recipes = load_seed_recipes()
    for recipe in seed_recipes:
        if recipe.genre == genre:
            return recipe
    if seed_recipes:
        return seed_recipes[0]
    raise RuntimeError(f"No GenreRecipe available for target genre '{genre}'")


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


class _PhaseTimer:
    """Lightweight per-stage stopwatch emitting flushed `[phase]` progress lines to stdout."""

    def __init__(self, *, emit: bool = True) -> None:
        self._start = time.monotonic()
        self._last = self._start
        self._emit = bool(emit)
        self.timings: dict[str, float] = {}

    def mark(self, phase_name: str, *, detail: str = "") -> float:
        now = time.monotonic()
        dt = round(max(0.0, now - self._last), 2)
        total = round(max(0.0, now - self._start), 2)
        self._last = now
        self.timings[phase_name] = round(self.timings.get(phase_name, 0.0) + dt, 2)
        if self._emit:
            suffix = f" ({detail})" if detail else ""
            print(f"[phase] {phase_name}: {dt:.2f}s (total={total:.1f}s){suffix}", flush=True)
        return dt

    def to_dict(self) -> dict[str, float]:
        out = dict(self.timings)
        out["total_sec"] = round(max(0.0, time.monotonic() - self._start), 2)
        return out


def render_summary_markdown(
    ticket: JobTicket,
    *,
    manifest: TrackManifest | None = None,
    verdict: CriticVerdict | None = None,
    dsp_report: DSPAnalysisReport | None = None,
    route_decision: RouteDecision | None = None,
    tutorial_youtube_url: str | None = None,
    flow_music_source_url: str | None = None,
    engine_used: str | None = None,
    execution_mode: str | None = None,
    live_readiness: str | None = None,
    neural_synthesis_note: str | None = None,
    neural_execution: Mapping[str, Any] | None = None,
    batch_id: str | None = None,
    gemini_critic_fallback_note: str | None = None,
    sound_cluster: Mapping[str, Any] | None = None,
    retake_at_sec: float | None = None,
    hotcues: Sequence[Mapping[str, Any]] | None = None,
    stems_artifacts: Mapping[str, Any] | None = None,
    inpaint_window: Mapping[str, Any] | None = None,
    saved_palette: Mapping[str, Any] | None = None,
    quality_mode: str = "fast",
    candidate_ranking: Mapping[str, Any] | None = None,
    taste_brain: Mapping[str, Any] | None = None,
    stemfx_telemetry: Mapping[str, Any] | None = None,
    universr_telemetry: Mapping[str, Any] | None = None,
    dettato_midi_telemetry: Mapping[str, Any] | None = None,
    stage_timings_sec: Mapping[str, float] | None = None,
    error_message: str | None = None,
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

    if engine_used:
        lines.append(f"- **Engine:** `{engine_used}`")

    if execution_mode:
        lines.append(f"- **Execution Mode:** `{execution_mode}`")

    if live_readiness:
        lines.append(f"- **Live Readiness:** `{live_readiness}`")

    if route_decision is not None:
        lines.append(f"- **Routing Reason:** {route_decision.reason}")

    if neural_synthesis_note:
        lines.append(f"- **Neural Synthesis:** {neural_synthesis_note}")

    if neural_execution is not None:
        lines.append(
            f"- **Neural Execution Mode:** `{neural_execution.get('mode', 'dsp_only')}` "
            f"(is_fallback=`{bool(neural_execution.get('is_fallback'))}`, "
            f"remix_strength=`{neural_execution.get('remix_strength', 0.65)}`)"
        )
        if neural_execution.get("checkpoint"):
            lines.append(f"- **Neural Checkpoint:** `{neural_execution['checkpoint']}`")
        if neural_execution.get("lora_adapter_name"):
            lines.append(f"- **LoRA Adapter:** `{neural_execution['lora_adapter_name']}`")
        if neural_execution.get("fallback_reason"):
            safe_fb = str(neural_execution["fallback_reason"]).replace("`", "'")
            lines.append(f"- **Neural Fallback Reason:** `{safe_fb}`")

    if batch_id:
        lines.append(f"- **Batch ID:** `{batch_id}`")

    if retake_at_sec is not None:
        lines.append(f"- **Retake At (sec):** `{retake_at_sec:g}s`")

    if error_message:
        lines.extend(
            [
                "",
                "## Failure Diagnostics",
                f"- **Error:** `{error_message}`",
            ]
        )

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
        if flow_music_source_url:
            lines.append(f"- **Flow Music Source URL:** `{flow_music_source_url}`")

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
        if verdict.gemini_structure_score is None and gemini_critic_fallback_note:
            safe_gemini_note = gemini_critic_fallback_note.replace("`", "'")
            gemini_score_line = f"- **Gemini Structure Score:** None (fallback: {safe_gemini_note})"
        else:
            gemini_score_line = f"- **Gemini Structure Score:** `{verdict.gemini_structure_score}`"
        lines.extend(
            [
                "",
                "## Calibrated 3-Gate Critic",
                f"- **Accepted:** `{verdict.accepted}`",
                f"- **DSP Hard Pass:** `{verdict.dsp_hard_pass}`",
                f"- **CLAP2 Anchor / Text Sim:** `{verdict.clap2_anchor_sim:.4f}` / "
                f"`{verdict.clap2_text_sim:.4f}`",
                gemini_score_line,
                f"- **Composite Score:** `{verdict.composite_score:.4f}`",
                f"- **Feedback:** {verdict.actionable_feedback}",
            ]
        )

    if sound_cluster is not None:
        refs = sound_cluster.get("references") or []
        match_score = sound_cluster.get("cluster_match_score")
        score_str = f"`{float(match_score):.4f}`" if match_score is not None else "`pending`"
        ref_labels = [
            f"`{r.get('filename', 'ref')}` ({round(float(r.get('weight', 0.0)) * 100)}%)"
            for r in refs
        ]
        lines.extend(
            [
                "",
                "## Sound Cluster (Mimic Palette)",
                f"- **References ({len(refs)}):** "
                + (", ".join(ref_labels) if ref_labels else "_None_"),
                f"- **Target BPM / Key / Swing:** `{sound_cluster.get('target_bpm')}` BPM / "
                f"`{sound_cluster.get('target_key_camelot')}` / "
                f"`{sound_cluster.get('target_swing_ratio')}%`",
                f"- **Target Loudness:** `{sound_cluster.get('target_lufs')} LUFS`",
                f"- **Matchering 2.0 Applied:** `{bool(sound_cluster.get('matchering_applied'))}`",
                f"- **Cluster Match Score:** {score_str}",
            ]
        )
        blueprint_text = str(sound_cluster.get("blueprint") or "").strip()
        if blueprint_text:
            lines.append(f"- **Blueprint:** {blueprint_text}")

    if saved_palette is not None:
        lines.extend(
            [
                "",
                "## Saved Sound Palette",
                f"- **Palette Name:** `{saved_palette.get('name')}` "
                f"(id: `{saved_palette.get('palette_id')}`)",
                f"- **Genre:** `{saved_palette.get('target_genre')}`",
            ]
        )

    if inpaint_window is not None:
        lines.extend(
            [
                "",
                "## Stable Audio 3 Inpaint",
                f"- **Window:** `{inpaint_window.get('start_sec')}s` → "
                f"`{inpaint_window.get('end_sec')}s`",
                f"- **Model Mode:** `{inpaint_window.get('model_mode')}`",
            ]
        )

    if stems_artifacts is not None:
        lines.extend(
            [
                "",
                "## Stem Lab (BS-RoFormer)",
                f"- **Separation Mode:** `{stems_artifacts.get('separation_mode')}`",
                f"- **Model Mode:** `{stems_artifacts.get('model_mode')}`",
            ]
        )
        if stems_artifacts.get("stems_link"):
            lines.append(f"- **Stems ZIP Link:** `{stems_artifacts['stems_link']}`")
        if stems_artifacts.get("vocals_link"):
            lines.append(f"- **Vocals Link:** `{stems_artifacts['vocals_link']}`")
        if stems_artifacts.get("instrumental_link"):
            lines.append(f"- **Clean Instrumental Link:** `{stems_artifacts['instrumental_link']}`")

    if hotcues:
        cue_strs = []
        for cue in hotcues:
            pos_s = int(cue.get("position_ms", 0)) // 1000
            mm, ss = divmod(pos_s, 60)
            cue_strs.append(
                f"`{cue.get('name', 'Cue')} {mm}:{ss:02d}` (bar {cue.get('bar_index', 0)})"
            )
        lines.extend(
            [
                "",
                "## Serato Auto Hotcues",
                f"- **Cues ({len(hotcues)}):** " + ", ".join(cue_strs),
            ]
        )

    if (
        candidate_ranking
        or taste_brain
        or stemfx_telemetry
        or universr_telemetry
        or dettato_midi_telemetry
        or quality_mode != "fast"
    ):
        lines.extend(["", "## Quality & Producer Taste Brain"])
        lines.append(f"- **Quality Mode:** `{quality_mode}`")
        if candidate_ranking:
            sel_idx = int(candidate_ranking.get("selected_index", 0)) + 1
            num_cands = int(candidate_ranking.get("num_candidates", 1))
            sel_score = candidate_ranking.get("selected_score")
            lines.append(
                f"- **Best-of-N Rerank:** Picked `#{sel_idx}/{num_cands}` "
                + (f"(score `{float(sel_score):.2f}/10`)" if sel_score is not None else "")
            )
        if taste_brain:
            stage = taste_brain.get("confidence_stage", "cold_start")
            aff = taste_brain.get("taste_affinity_score")
            lines.append(
                f"- **Taste Stage:** `{stage}`"
                + (f" · Affinity `{float(aff):.2f}`" if aff is not None else "")
            )
        if stemfx_telemetry:
            lines.append(
                f"- **StemFX Transfer:** `{stemfx_telemetry.get('mode', 'applied')}` "
                f"(chains: `{len(stemfx_telemetry.get('chains') or {})}`)"
            )
        if universr_telemetry:
            lines.append(
                f"- **UniverSR 48k Pre-Restore:** `{universr_telemetry.get('mode', 'applied')}` "
                f"(`{universr_telemetry.get('input_sample_rate', 48000)}` Hz -> "
                f"`{universr_telemetry.get('output_sample_rate', 48000)}` Hz)"
            )
        if dettato_midi_telemetry:
            mode_str = dettato_midi_telemetry.get("mode", "applied")
            lines.append(
                f"- **Dettato Multi-Track MIDI:** `{mode_str}` "
                f"(`{dettato_midi_telemetry.get('total_notes', 0)}` notes, "
                f"`{dettato_midi_telemetry.get('license', 'Apache-2.0')}`)"
            )

    if stage_timings_sec:
        timing_parts = [
            f"`{k}={float(v):.1f}s`" for k, v in stage_timings_sec.items() if float(v) > 0.0
        ]
        if timing_parts:
            lines.extend(["", "## Stage Timings", "- " + " · ".join(timing_parts)])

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


def _resolve_telemetry_paths(
    summary_path: Path,
    *,
    latest_status_path: Path | None = None,
    run_history_path: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve `docs/latest_status.json` & `docs/run_history.json` alongside `SUMMARY.md`."""
    if summary_path == Path("SUMMARY.md"):
        default_latest = DEFAULT_LATEST_STATUS_PATH
        default_history = DEFAULT_RUN_HISTORY_PATH
    else:
        default_latest = summary_path.parent / "docs" / "latest_status.json"
        default_history = summary_path.parent / "docs" / "run_history.json"
    return (
        latest_status_path if latest_status_path is not None else default_latest,
        run_history_path if run_history_path is not None else default_history,
    )


def _infer_neural_synthesis_status(note: str | None) -> str:
    lowered = (note or "").strip().lower()
    if lowered.startswith("completed"):
        return "completed"
    if lowered.startswith("skipped"):
        return "skipped"
    if lowered.startswith("fallback"):
        return "fallback"
    if lowered.startswith("deferred"):
        return "deferred"
    return "not_run"


def build_telemetry_payload(
    ticket: JobTicket,
    *,
    manifest: TrackManifest | None = None,
    filename: str | None = None,
    target_genre: TargetGenre | None = None,
    rights_confirmed: bool | None = None,
    private_unreleased: bool | None = None,
    verdict: CriticVerdict | None = None,
    dsp_report: DSPAnalysisReport | None = None,
    route_decision: RouteDecision | None = None,
    readiness: LiveReadinessReport | None = None,
    live_readiness_summary: str | None = None,
    injected_drive: bool = False,
    injected_b2: bool = False,
    injected_neon: bool = False,
    engine_requested: str = DEFAULT_SYNTH_ENGINE,
    engine_used: str | None = None,
    execution_mode: str | None = None,
    tutorial_youtube_url: str | None = None,
    flow_music_source_url: str | None = None,
    neural_synthesis_status: str | None = None,
    neural_synthesis_mode: str | None = None,
    neural_synthesis_gpu: str | None = None,
    neural_synthesis_elapsed_sec: float | None = None,
    neural_synthesis_note: str | None = None,
    neural_execution: Mapping[str, Any] | None = None,
    batch_id: str | None = None,
    staging_provider: str | None = None,
    gemini_critic_fallback_note: str | None = None,
    clap2_scorer_mode: str | None = None,
    clap2_tunejury_score: float | None = None,
    clap2_fallback_reason: str | None = None,
    sound_cluster: Mapping[str, Any] | None = None,
    retake_at_sec: float | None = None,
    hotcues: Sequence[Mapping[str, Any]] | None = None,
    stems_artifacts: Mapping[str, Any] | None = None,
    inpaint_window: Mapping[str, Any] | None = None,
    saved_palette: Mapping[str, Any] | None = None,
    quality_mode: str = "fast",
    candidate_ranking: Mapping[str, Any] | None = None,
    taste_brain: Mapping[str, Any] | None = None,
    stemfx_telemetry: Mapping[str, Any] | None = None,
    universr_telemetry: Mapping[str, Any] | None = None,
    dettato_midi_telemetry: Mapping[str, Any] | None = None,
    stage_timings_sec: Mapping[str, float] | None = None,
    b2_egress_guard: Mapping[str, Any] | None = None,
    error_message: str | None = None,
    started_utc: str | None = None,
    timestamp_utc: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build secret-free structured telemetry JSON for Audio-Swarm Studio UI."""
    updated_ts = timestamp_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    started_ts = started_utc or updated_ts
    resolved_engine_used = engine_used or engine_requested

    readiness_obj: dict[str, Any] = {
        "drive": bool((readiness.drive_ready if readiness else False) or injected_drive),
        "b2": bool((readiness.b2_ready if readiness else False) or injected_b2),
        "neon": bool((readiness.neon_ready if readiness else False) or injected_neon),
        "gemini": bool(readiness.gemini_ready if readiness else False),
        "modal": bool(readiness.modal_ready if readiness else False),
        "summary": live_readiness_summary or "",
    }

    dsp_obj: dict[str, Any] | None = None
    if dsp_report is not None:
        dsp_obj = {
            "bpm": round(float(dsp_report.bpm), 2),
            "key_camelot": dsp_report.key_camelot,
            "key_musical": dsp_report.key_musical,
            "swing_ratio_pct": round(float(dsp_report.swing_ratio_pct), 2),
            "sub_mono_correlation_120hz": round(float(dsp_report.sub_mono_correlation_120hz), 4),
            "integrated_lufs": round(float(dsp_report.integrated_lufs), 2),
            "true_peak_dbtp": round(float(dsp_report.true_peak_dbtp), 2),
            "crest_factor_db": round(float(dsp_report.crest_factor_db), 2),
        }

    critic_obj: dict[str, Any] | None = None
    if verdict is not None:
        critic_obj = {
            "accepted": bool(verdict.accepted),
            "dsp_hard_pass": bool(verdict.dsp_hard_pass),
            "dsp_failures": list(verdict.dsp_failures),
            "clap2_anchor_sim": round(float(verdict.clap2_anchor_sim), 4),
            "clap2_text_sim": round(float(verdict.clap2_text_sim), 4),
            "clap2_scorer_mode": clap2_scorer_mode,
            "clap2_tunejury_score": (
                round(float(clap2_tunejury_score), 2) if clap2_tunejury_score is not None else None
            ),
            "clap2_fallback_reason": clap2_fallback_reason,
            "gemini_structure_score": (
                round(float(verdict.gemini_structure_score), 4)
                if verdict.gemini_structure_score is not None
                else None
            ),
            "gemini_fallback_note": gemini_critic_fallback_note,
            "composite_score": round(float(verdict.composite_score), 4),
            "feedback": verdict.actionable_feedback,
        }

    artifacts = dict(ticket.output_artifacts)
    stems_link = (stems_artifacts or {}).get("stems_link") or artifacts.get(
        "drive_output_stems_link"
    )
    vocals_link = (stems_artifacts or {}).get("vocals_link") or artifacts.get(
        "drive_output_vocals_link"
    )
    instrumental_link = (stems_artifacts or {}).get("instrumental_link") or artifacts.get(
        "drive_output_instrumental_link"
    )
    dub_mp3_link = artifacts.get("drive_output_dub_mp3_link")
    acapella_mp3_link = artifacts.get("drive_output_acapella_mp3_link")
    stems_pack_link = artifacts.get("drive_output_stems_pack_link")
    source_drive_file_id = (
        manifest.source_drive_file_id
        if manifest is not None and manifest.source_drive_file_id
        else None
    )
    output_obj: dict[str, Any] = {
        "drive_output_status": artifacts.get("drive_output_status"),
        "drive_output_filename": artifacts.get("drive_output_filename"),
        "drive_output_file_id": artifacts.get("drive_output_file_id"),
        "drive_output_link": artifacts.get("drive_output_link"),
        "drive_output_mp3_filename": artifacts.get("drive_output_mp3_filename"),
        "drive_output_mp3_file_id": artifacts.get("drive_output_mp3_file_id"),
        "drive_output_mp3_link": artifacts.get("drive_output_mp3_link"),
        "drive_output_dub_mp3_filename": artifacts.get("drive_output_dub_mp3_filename"),
        "drive_output_dub_mp3_file_id": artifacts.get("drive_output_dub_mp3_file_id"),
        "drive_output_dub_mp3_link": dub_mp3_link,
        "drive_output_acapella_mp3_filename": artifacts.get("drive_output_acapella_mp3_filename"),
        "drive_output_acapella_mp3_file_id": artifacts.get("drive_output_acapella_mp3_file_id"),
        "drive_output_acapella_mp3_link": acapella_mp3_link,
        "drive_output_stems_pack_filename": artifacts.get("drive_output_stems_pack_filename"),
        "drive_output_stems_pack_file_id": artifacts.get("drive_output_stems_pack_file_id"),
        "drive_output_stems_pack_link": stems_pack_link,
        "midi_link": artifacts.get("drive_output_midi_link"),
        "stems_link": stems_link,
        "vocals_link": vocals_link,
        "instrumental_link": instrumental_link,
        "staging_b2_key": artifacts.get("staging_b2_key"),
        "version_hash": artifacts.get("version_hash"),
        "all": artifacts,
    }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "started_utc": started_ts,
        "updated_utc": updated_ts,
        "job_id": str(ticket.job_id),
        "track_id": str(ticket.track_id),
        "status": ticket.status,
        "execution_mode": execution_mode or "offline_dry_run",
        "compute_tier": ticket.compute_tier,
        "retries": int(ticket.retry_count),
        "estimated_cost_usd": round(float(ticket.estimated_cost_usd), 4),
        "engine_requested": engine_requested,
        "engine_used": resolved_engine_used,
        "target_genre": manifest.target_genre if manifest is not None else target_genre,
        "original_filename": manifest.original_filename if manifest is not None else filename,
        "source_drive_file_id": source_drive_file_id,
        "rights_attestation_confirmed": (
            manifest.rights_attestation_confirmed if manifest is not None else rights_confirmed
        ),
        "is_private_unreleased": (
            manifest.is_private_unreleased if manifest is not None else private_unreleased
        ),
        "tutorial_youtube_url": tutorial_youtube_url,
        "flow_music_source_url": flow_music_source_url,
        "routing_reason": route_decision.reason if route_decision is not None else None,
        "live_readiness": readiness_obj,
        "neural_synthesis": {
            "status": neural_synthesis_status
            or _infer_neural_synthesis_status(neural_synthesis_note),
            "engine": resolved_engine_used,
            "model_mode": neural_synthesis_mode or artifacts.get("synth_model_mode"),
            "gpu_type": neural_synthesis_gpu or artifacts.get("synth_gpu_type"),
            "elapsed_sec": (
                round(float(neural_synthesis_elapsed_sec), 3)
                if neural_synthesis_elapsed_sec is not None
                else None
            ),
            "retake_at_sec": retake_at_sec,
            "note": neural_synthesis_note,
        },
        "neural_execution": (
            dict(neural_execution)
            if neural_execution is not None
            else build_neural_execution_telemetry(
                mode=(
                    "dsp_only"
                    if resolved_engine_used in ("dsp_master_only", "symbolic_music_skill")
                    else (
                        "fallback"
                        if (
                            neural_synthesis_status == "fallback"
                            or _infer_neural_synthesis_status(neural_synthesis_note) == "fallback"
                        )
                        else "dsp_only"
                    )
                ),
                is_fallback=(
                    neural_synthesis_status == "fallback"
                    or _infer_neural_synthesis_status(neural_synthesis_note) == "fallback"
                ),
                checkpoint="",
                fallback_reason=(
                    neural_synthesis_note
                    if (
                        neural_synthesis_status == "fallback"
                        or _infer_neural_synthesis_status(neural_synthesis_note) == "fallback"
                    )
                    else None
                ),
            )
        ),
        "batch_id": (batch_id.strip() if batch_id else None),
        "staging_provider": (
            staging_provider
            or (readiness.staging_provider if readiness is not None else "backblaze_b2")
        ),
        "retake_at_sec": retake_at_sec,
        "sound_cluster": dict(sound_cluster) if sound_cluster is not None else None,
        "hotcues": [dict(c) for c in hotcues] if hotcues else [],
        "stems_artifacts": dict(stems_artifacts) if stems_artifacts is not None else None,
        "inpaint_window": dict(inpaint_window) if inpaint_window is not None else None,
        "saved_palette": dict(saved_palette) if saved_palette is not None else None,
        "quality_mode": quality_mode,
        "candidate_ranking": (dict(candidate_ranking) if candidate_ranking is not None else None),
        "taste_brain": dict(taste_brain) if taste_brain is not None else None,
        "stemfx_telemetry": dict(stemfx_telemetry) if stemfx_telemetry is not None else None,
        "universr_telemetry": (
            dict(universr_telemetry) if universr_telemetry is not None else None
        ),
        "dettato_midi_telemetry": (
            dict(dettato_midi_telemetry) if dettato_midi_telemetry is not None else None
        ),
        "stage_timings_sec": (
            {str(k): round(float(v), 2) for k, v in stage_timings_sec.items()}
            if stage_timings_sec
            else None
        ),
        "artifacts": {
            "status": artifacts.get("drive_output_status"),
            "mp3_link": artifacts.get("drive_output_mp3_link"),
            "dub_mp3_link": dub_mp3_link,
            "acapella_mp3_link": acapella_mp3_link,
            "stems_pack_link": stems_pack_link,
            "aiff_link": artifacts.get("drive_output_link"),
            "midi_link": artifacts.get("drive_output_midi_link"),
            "stems_link": stems_link,
            "vocals_link": vocals_link,
            "instrumental_link": instrumental_link,
        },
        "b2_egress_guard": (
            dict(b2_egress_guard) if b2_egress_guard is not None else _build_b2_egress_guard()
        ),
        "dsp_physics": dsp_obj,
        "critic_gates": critic_obj,
        "output_artifacts": output_obj,
        "error": error_message,
    }
    sanitized: dict[str, Any] = _redact_secrets_recursive(payload, env)
    return sanitized


def write_telemetry_json(
    payload: Mapping[str, Any],
    *,
    latest_status_path: Path,
    run_history_path: Path,
    env: Mapping[str, str] | None = None,
    max_entries: int = MAX_RUN_HISTORY_ENTRIES,
) -> tuple[Path, Path]:
    """Persist `docs/latest_status.json` and prepend/trim `docs/run_history.json` (last 15)."""
    clean_payload = _redact_secrets_recursive(dict(payload), env)

    prior_runs: list[dict[str, Any]] = []
    if run_history_path.is_file():
        with contextlib.suppress(Exception):
            existing = json.loads(run_history_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
                prior_runs = [item for item in existing["runs"] if isinstance(item, dict)]
            elif isinstance(existing, list):
                prior_runs = [item for item in existing if isinstance(item, dict)]

    current_job_id = str(clean_payload.get("job_id") or "")
    deduped = [
        r for r in prior_runs if not current_job_id or str(r.get("job_id")) != current_job_id
    ]
    all_runs_for_mtd = [clean_payload, *deduped]
    staging_provider = str(clean_payload.get("staging_provider") or "backblaze_b2")
    clean_payload["free_tier_telemetry"] = compute_free_tier_telemetry(
        all_runs_for_mtd,
        staging_provider=staging_provider,
        modal_soft_cap_usd=load_modal_policy().soft_cap_usd,
        reference_utc=str(clean_payload.get("updated_utc") or "") or None,
    )

    latest_status_path.parent.mkdir(parents=True, exist_ok=True)
    latest_status_path.write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")

    updated_runs = all_runs_for_mtd[: max(1, int(max_entries))]

    history_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "updated_utc": str(
            clean_payload.get("updated_utc") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
        "max_entries": int(max_entries),
        "runs": updated_runs,
    }
    run_history_path.parent.mkdir(parents=True, exist_ok=True)
    run_history_path.write_text(json.dumps(history_doc, indent=2) + "\n", encoding="utf-8")
    return latest_status_path, run_history_path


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
    latest_status_path: Path | None = None,
    run_history_path: Path | None = None,
    colab_output_dir: Path | None = None,
    tutorial_youtube_url: str | None = None,
    flow_music_source_url: str | None = None,
    engine: SynthEngineChoice = DEFAULT_SYNTH_ENGINE,
    execution_mode: str | None = None,
    live_readiness: str | None = None,
    readiness_report: LiveReadinessReport | None = None,
    neural_synthesis_note: str | None = None,
    neural_execution: Mapping[str, Any] | None = None,
    batch_id: str | None = None,
    staging_provider: str | None = None,
    sound_cluster: Mapping[str, Any] | None = None,
    retake_at_sec: float | None = None,
    hotcues: Sequence[Mapping[str, Any]] | None = None,
    stems_artifacts: Mapping[str, Any] | None = None,
    inpaint_window: Mapping[str, Any] | None = None,
    saved_palette: Mapping[str, Any] | None = None,
    b2_egress_guard: Mapping[str, Any] | None = None,
    lease_owner: str = "github-actions-orchestrator",
    job_id: UUID | None = None,
    env: Mapping[str, str] | None = None,
) -> OrchestratorRunResult:
    """Route a track job via $0 Compute Router, execute swarm or Manual Colab, and write summary."""
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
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
                        if published.get("web_view_link"):
                            updated_artifacts["drive_output_link"] = str(published["web_view_link"])
                        updated_artifacts["drive_output_status"] = "uploaded"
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

    updated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary_md = render_summary_markdown(
        ticket,
        manifest=verified_manifest,
        verdict=verdict,
        dsp_report=dsp_report,
        route_decision=decision,
        tutorial_youtube_url=tutorial_youtube_url,
        flow_music_source_url=flow_music_source_url,
        engine_used=engine,
        execution_mode=execution_mode,
        live_readiness=live_readiness,
        neural_synthesis_note=neural_synthesis_note,
        neural_execution=neural_execution,
        batch_id=batch_id,
        sound_cluster=sound_cluster,
        retake_at_sec=retake_at_sec,
        hotcues=hotcues,
        stems_artifacts=stems_artifacts,
        inpaint_window=inpaint_window,
        saved_palette=saved_palette,
        timestamp_utc=updated_utc,
    )
    written_path = (
        write_summary_markdown(summary_path, summary_md) if summary_path is not None else None
    )
    written_latest: Path | None = None
    written_history: Path | None = None
    if summary_path is not None or latest_status_path is not None or run_history_path is not None:
        resolved_latest, resolved_history = _resolve_telemetry_paths(
            summary_path if summary_path is not None else Path("SUMMARY.md"),
            latest_status_path=latest_status_path,
            run_history_path=run_history_path,
        )
        telemetry = build_telemetry_payload(
            ticket,
            manifest=verified_manifest,
            verdict=verdict,
            dsp_report=dsp_report,
            route_decision=decision,
            readiness=readiness_report,
            live_readiness_summary=live_readiness,
            engine_requested=engine,
            engine_used=engine,
            execution_mode=execution_mode,
            tutorial_youtube_url=tutorial_youtube_url,
            flow_music_source_url=flow_music_source_url,
            neural_synthesis_note=neural_synthesis_note,
            neural_execution=neural_execution,
            batch_id=batch_id,
            staging_provider=staging_provider,
            sound_cluster=sound_cluster,
            retake_at_sec=retake_at_sec,
            hotcues=hotcues,
            stems_artifacts=stems_artifacts,
            inpaint_window=inpaint_window,
            saved_palette=saved_palette,
            b2_egress_guard=b2_egress_guard,
            started_utc=started_utc,
            timestamp_utc=updated_utc,
            env=env,
        )
        written_latest, written_history = write_telemetry_json(
            telemetry,
            latest_status_path=resolved_latest,
            run_history_path=resolved_history,
            env=env,
        )

    return OrchestratorRunResult(
        ticket=ticket,
        route_decision=decision,
        summary_markdown=summary_md,
        summary_path=written_path,
        verdict=verdict,
        colab_notebook_path=colab_notebook_path,
        latest_status_path=written_latest,
        run_history_path=written_history,
    )


def _write_failure_summary(
    *,
    summary_path: Path,
    latest_status_path: Path,
    run_history_path: Path,
    ticket: JobTicket,
    route_decision: RouteDecision,
    execution_mode: str,
    live_readiness: str,
    readiness: LiveReadinessReport | None,
    error_message: str,
    manifest: TrackManifest | None = None,
    filename: str | None = None,
    target_genre: TargetGenre | None = None,
    rights_confirmed: bool | None = None,
    private_unreleased: bool | None = None,
    dsp_report: DSPAnalysisReport | None = None,
    verdict: CriticVerdict | None = None,
    tutorial_youtube_url: str | None = None,
    flow_music_source_url: str | None = None,
    engine_requested: str = DEFAULT_SYNTH_ENGINE,
    engine_used: str | None = None,
    neural_synthesis_status: str | None = None,
    neural_synthesis_mode: str | None = None,
    neural_synthesis_gpu: str | None = None,
    neural_synthesis_elapsed_sec: float | None = None,
    neural_synthesis_note: str | None = None,
    neural_execution: Mapping[str, Any] | None = None,
    batch_id: str | None = None,
    staging_provider: str | None = None,
    gemini_critic_fallback_note: str | None = None,
    sound_cluster: Mapping[str, Any] | None = None,
    retake_at_sec: float | None = None,
    hotcues: Sequence[Mapping[str, Any]] | None = None,
    stems_artifacts: Mapping[str, Any] | None = None,
    inpaint_window: Mapping[str, Any] | None = None,
    saved_palette: Mapping[str, Any] | None = None,
    quality_mode: str = "fast",
    stage_timings_sec: Mapping[str, float] | None = None,
    b2_egress_guard: Mapping[str, Any] | None = None,
    started_utc: str | None = None,
    injected_drive: bool = False,
    injected_b2: bool = False,
    injected_neon: bool = False,
    env: Mapping[str, str] | None = None,
) -> Path:
    updated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    failed_ticket = ticket.model_copy(update={"status": "failed"})
    summary_md = render_summary_markdown(
        failed_ticket,
        manifest=manifest,
        verdict=verdict,
        dsp_report=dsp_report,
        route_decision=route_decision,
        tutorial_youtube_url=tutorial_youtube_url,
        flow_music_source_url=flow_music_source_url,
        engine_used=engine_used or engine_requested,
        execution_mode=execution_mode,
        live_readiness=live_readiness,
        neural_synthesis_note=neural_synthesis_note,
        neural_execution=neural_execution,
        batch_id=batch_id,
        gemini_critic_fallback_note=gemini_critic_fallback_note,
        sound_cluster=sound_cluster,
        retake_at_sec=retake_at_sec,
        hotcues=hotcues,
        stems_artifacts=stems_artifacts,
        inpaint_window=inpaint_window,
        saved_palette=saved_palette,
        quality_mode=quality_mode,
        stage_timings_sec=stage_timings_sec,
        error_message=error_message,
        timestamp_utc=updated_utc,
    )
    written = write_summary_markdown(summary_path, summary_md)
    telemetry = build_telemetry_payload(
        failed_ticket,
        manifest=manifest,
        filename=filename,
        target_genre=target_genre,
        rights_confirmed=rights_confirmed,
        private_unreleased=private_unreleased,
        verdict=verdict,
        dsp_report=dsp_report,
        route_decision=route_decision,
        readiness=readiness,
        live_readiness_summary=live_readiness,
        injected_drive=injected_drive,
        injected_b2=injected_b2,
        injected_neon=injected_neon,
        engine_requested=engine_requested,
        engine_used=engine_used or engine_requested,
        execution_mode=execution_mode,
        tutorial_youtube_url=tutorial_youtube_url,
        flow_music_source_url=flow_music_source_url,
        neural_synthesis_status=neural_synthesis_status,
        neural_synthesis_mode=neural_synthesis_mode,
        neural_synthesis_gpu=neural_synthesis_gpu,
        neural_synthesis_elapsed_sec=neural_synthesis_elapsed_sec,
        neural_synthesis_note=neural_synthesis_note,
        neural_execution=neural_execution,
        batch_id=batch_id,
        staging_provider=staging_provider,
        gemini_critic_fallback_note=gemini_critic_fallback_note,
        sound_cluster=sound_cluster,
        retake_at_sec=retake_at_sec,
        hotcues=hotcues,
        stems_artifacts=stems_artifacts,
        inpaint_window=inpaint_window,
        saved_palette=saved_palette,
        quality_mode=quality_mode,
        stage_timings_sec=stage_timings_sec,
        b2_egress_guard=b2_egress_guard,
        error_message=error_message,
        started_utc=started_utc,
        timestamp_utc=updated_utc,
        env=env,
    )
    write_telemetry_json(
        telemetry,
        latest_status_path=latest_status_path,
        run_history_path=run_history_path,
        env=env,
    )
    return written


def _cancel_modal_call_best_effort(call: Any) -> None:
    """Best-effort non-blocking cancellation of a Modal FunctionCall to stop crash-loops."""
    cancel_fn = getattr(call, "cancel", None)
    if not callable(cancel_fn):
        return

    def _do_cancel() -> None:
        with contextlib.suppress(Exception):
            cancel_fn(terminate_containers=True)

    threading.Thread(target=_do_cancel, name="modal-call-cancel", daemon=True).start()


def _invoke_modal_remote_function(
    function_name: str,
    call_kwargs: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke a deployed Modal `audio-swarm-synth` remote function with bounded daemon timeout."""
    import modal

    resolved_timeout = (
        float(timeout_sec) if timeout_sec is not None else resolve_modal_remote_timeout_sec(env)
    )
    bounded_timeout = max(0.01, resolved_timeout)
    prior_env: dict[str, str | None] = {}
    if env is not None:
        for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
            val = (env.get(key) or "").strip()
            if val:
                prior_env[key] = os.environ.get(key)
                os.environ[key] = val

    done_event = threading.Event()
    result_holder: list[Mapping[str, Any]] = []
    error_holder: list[BaseException] = []
    spawned_call: list[Any] = []

    def _call_remote() -> None:
        try:
            remote_fn = modal.Function.from_name(MODAL_APP_NAME, function_name)
            spawn_fn = getattr(remote_fn, "spawn", None)
            if callable(spawn_fn):
                call = spawn_fn(**dict(call_kwargs))
                spawned_call.append(call)
                res: Mapping[str, Any] = call.get(timeout=bounded_timeout)
            else:
                res = remote_fn.remote(**dict(call_kwargs))
            result_holder.append(res)
        except BaseException as exc:
            if spawned_call and isinstance(exc, TimeoutError):
                _cancel_modal_call_best_effort(spawned_call[0])
            error_holder.append(exc)
        finally:
            done_event.set()

    worker = threading.Thread(target=_call_remote, name=f"modal-{function_name}", daemon=True)
    try:
        worker.start()
        finished = done_event.wait(timeout=bounded_timeout)
        if not finished:
            if spawned_call:
                _cancel_modal_call_best_effort(spawned_call[0])
            raise TimeoutError(
                f"Modal remote call '{MODAL_APP_NAME}.{function_name}' "
                f"timed out after {bounded_timeout:g}s"
            )
        if error_holder:
            raise error_holder[0]
        if not result_holder:
            raise RuntimeError(
                f"Modal remote call '{MODAL_APP_NAME}.{function_name}' returned no result"
            )
        return result_holder[0]
    finally:
        for key, old_val in prior_env.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def _invoke_modal_synthesize_remix(
    *,
    synthesis_request: dict[str, Any],
    b2_source_key: str,
    b2_output_key: str,
    b2_config: dict[str, str],
    conditioning: dict[str, Any],
    engine: str | None = None,
    retake_at_sec: float | None = None,
    strict_neural: bool = True,
    remix_strength: float = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float = 0.75,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke deployed Modal `audio-swarm-synth` -> `synthesize_remix` with hard bounded timeout."""
    call_kwargs: dict[str, Any] = {
        "synthesis_request": synthesis_request,
        "b2_source_key": b2_source_key,
        "b2_output_key": b2_output_key,
        "b2_config": b2_config,
        "conditioning": conditioning,
        "strict_neural": bool(strict_neural),
        "remix_strength": float(remix_strength),
        "lora_adapter_name": lora_adapter_name,
        "lora_scale": float(lora_scale),
    }
    if engine:
        call_kwargs["engine"] = engine
    if retake_at_sec is not None:
        call_kwargs["retake_at_sec"] = retake_at_sec
    return _invoke_modal_remote_function(
        MODAL_SYNTH_FUNCTION_NAME,
        call_kwargs,
        env=env,
        timeout_sec=timeout_sec,
    )


def _invoke_modal_separate_stems(
    *,
    b2_source_key: str,
    b2_output_prefix: str,
    separation_mode: str,
    b2_config: dict[str, str],
    strict_neural: bool = True,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke deployed Modal `audio-swarm-synth` -> `separate_stems_roformer`."""
    return _invoke_modal_remote_function(
        MODAL_ROFORMER_FUNCTION_NAME,
        {
            "b2_source_key": b2_source_key,
            "b2_output_prefix": b2_output_prefix,
            "separation_mode": separation_mode,
            "b2_config": b2_config,
            "strict_neural": bool(strict_neural),
        },
        env=env,
        timeout_sec=timeout_sec,
    )


def _invoke_modal_inpaint_stable_audio(
    *,
    b2_source_key: str,
    b2_output_key: str,
    inpaint_start_sec: float,
    inpaint_end_sec: float,
    creative_prompt: str,
    target_genre: str,
    b2_config: dict[str, str],
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke deployed Modal `audio-swarm-synth` -> `inpaint_stable_audio`."""
    return _invoke_modal_remote_function(
        MODAL_INPAINT_FUNCTION_NAME,
        {
            "b2_source_key": b2_source_key,
            "b2_output_key": b2_output_key,
            "inpaint_start_sec": inpaint_start_sec,
            "inpaint_end_sec": inpaint_end_sec,
            "creative_prompt": creative_prompt,
            "target_genre": target_genre,
            "b2_config": b2_config,
        },
        env=env,
        timeout_sec=timeout_sec,
    )


def _invoke_modal_score_clap2(
    *,
    b2_candidate_key: str,
    b2_anchor_key: str = "",
    text_prompt: str = "",
    b2_config: dict[str, str],
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke deployed Modal `audio-swarm-synth` -> `score_clap2_similarity` (CLAP2-L)."""
    return _invoke_modal_remote_function(
        MODAL_CLAP2_FUNCTION_NAME,
        {
            "b2_candidate_key": b2_candidate_key,
            "b2_anchor_key": b2_anchor_key,
            "text_prompt": text_prompt,
            "b2_config": b2_config,
        },
        env=env,
        timeout_sec=timeout_sec,
    )


def _invoke_modal_extract_clap2_embeddings(
    *,
    b2_audio_keys: Sequence[str],
    b2_config: dict[str, str],
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Mapping[str, Any]:
    """Invoke deployed Modal `audio-swarm-synth` -> `extract_clap2_embeddings` (CLAP2-L)."""
    return _invoke_modal_remote_function(
        MODAL_CLAP2_EMBED_FUNCTION_NAME,
        {
            "b2_audio_keys": list(b2_audio_keys),
            "b2_config": b2_config,
        },
        env=env,
        timeout_sec=timeout_sec,
    )


def _prepare_compact_clap2_excerpt(
    source_audio_path: Path,
    dst_wav_path: Path,
    *,
    target_sr: int = 32000,
    max_duration_sec: float = 45.0,
) -> Path:
    """Create a compact 32 kHz mono 16-bit WAV (<=45s slice, ~2.8 MB) for fast CLAP2 scoring."""
    stereo, sr = load_stereo_audio(source_audio_path)
    mono = to_mono(stereo)
    if sr <= 0 or mono.size == 0:
        return source_audio_path

    max_src_samples = max(64, round(max_duration_sec * float(sr)))
    if mono.size > max_src_samples:
        start = max(0, (mono.size - max_src_samples) // 2)
        mono = mono[start : start + max_src_samples]

    if sr != target_sr:
        import math as _math

        from scipy import signal as _scipy_signal  # type: ignore[import-untyped]

        g = _math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        mono = np.asarray(_scipy_signal.resample_poly(mono, up, down), dtype=np.float64)

    mono = np.clip(np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav_path), mono, target_sr, subtype="PCM_16", format="WAV")
    return dst_wav_path


class ModalCLAP2Scorer:
    """Modal GPU CLAP2-L scorer with fail-soft fallback to CPU `SpectralAnchorCLAP2Scorer`."""

    def __init__(
        self,
        *,
        b2_client: B2StagingClient,
        b2_worker_cfg: dict[str, str],
        track_id: str,
        b2_anchor_key: str = "",
        invoker: Callable[..., Mapping[str, Any]] | None = None,
        env: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        fallback_scorer: SpectralAnchorCLAP2Scorer | None = None,
    ) -> None:
        self._b2_client = b2_client
        self._b2_worker_cfg = dict(b2_worker_cfg)
        self._track_id = track_id
        self._b2_anchor_key = b2_anchor_key
        self._invoker = invoker
        self._env = env
        self._timeout_sec = timeout_sec
        self._fallback = fallback_scorer or SpectralAnchorCLAP2Scorer()
        self.last_mode: str = "uncalled"
        self.last_tunejury_score: float | None = None
        self.last_fallback_reason: str | None = None
        self.last_uploaded_bytes: int = 0

    def score(
        self,
        candidate_audio_path: Path,
        *,
        anchor_audio_path: Path | None,
        text_prompt: str,
        model_id: str,
    ) -> tuple[float, float]:
        cand_key = f"critic/{self._track_id}/candidate_clap2.wav"
        bounded_timeout = min(float(self._timeout_sec or 120.0), 120.0)
        tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-prep-"))
        try:
            upload_path = candidate_audio_path
            with contextlib.suppress(Exception):
                compact = _prepare_compact_clap2_excerpt(
                    candidate_audio_path,
                    tmp_dir / "candidate_clap2_32k.wav",
                )
                if compact.is_file() and compact.stat().st_size > 0:
                    upload_path = compact
            self.last_uploaded_bytes = (
                int(upload_path.stat().st_size) if upload_path.is_file() else 0
            )
            self._b2_client.upload_file(
                upload_path,
                cand_key,
                content_type="audio/wav",
            )
            if self._invoker is not None:
                res = self._invoker(
                    b2_candidate_key=cand_key,
                    b2_anchor_key=self._b2_anchor_key,
                    text_prompt=text_prompt,
                    b2_config=self._b2_worker_cfg,
                )
            else:
                res = _invoke_modal_score_clap2(
                    b2_candidate_key=cand_key,
                    b2_anchor_key=self._b2_anchor_key,
                    text_prompt=text_prompt,
                    b2_config=self._b2_worker_cfg,
                    env=self._env,
                    timeout_sec=bounded_timeout,
                )
            raw_anchor = res.get("anchor_sim", res.get("anchor_similarity"))
            raw_text = res.get("text_sim", res.get("text_similarity"))
            raw_tj = res.get("tunejury_preference_score")
            if isinstance(raw_tj, (int, float)):
                self.last_tunejury_score = round(float(raw_tj), 2)
            raw_fb = str(res.get("fallback_reason") or "").strip() or None
            if isinstance(raw_text, (int, float)):
                anchor_sim = (
                    max(0.0, min(1.0, float(raw_anchor)))
                    if isinstance(raw_anchor, (int, float))
                    else 0.85
                )
                text_sim = max(0.0, min(1.0, float(raw_text)))
                self.last_mode = str(res.get("model_mode") or res.get("mode") or "modal_clap2_l")
                if (
                    bool(res.get("is_fallback"))
                    or self.last_mode == "deterministic_spectral_fallback"
                ):
                    self.last_fallback_reason = raw_fb or "spectral_fallback"
                else:
                    self.last_fallback_reason = raw_fb
                print(
                    f"[phase] clap2_modal: mode={self.last_mode} "
                    f"tunejury={self.last_tunejury_score} "
                    f"upload_kb={self.last_uploaded_bytes // 1024} "
                    f"fallback={self.last_fallback_reason or 'none'}",
                    flush=True,
                )
                return anchor_sim, text_sim
        except Exception as exc:
            self.last_fallback_reason = sanitize_error_message(exc, self._env)[:200]
            print(
                f"[phase] clap2_modal: error={self.last_fallback_reason}",
                flush=True,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        self.last_mode = "spectral_anchor_fallback"
        return self._fallback.score(
            candidate_audio_path,
            anchor_audio_path=anchor_audio_path,
            text_prompt=text_prompt,
            model_id=model_id,
        )


def _call_custom_modal_invoker(
    invoker: Callable[..., Mapping[str, Any]],
    *,
    synthesis_request: dict[str, Any],
    b2_source_key: str,
    b2_output_key: str,
    b2_config: dict[str, str],
    conditioning: dict[str, Any],
    engine: str,
    retake_at_sec: float | None = None,
    strict_neural: bool = True,
    remix_strength: float = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float = 0.75,
) -> Mapping[str, Any]:
    kwargs: dict[str, Any] = {
        "synthesis_request": synthesis_request,
        "b2_source_key": b2_source_key,
        "b2_output_key": b2_output_key,
        "b2_config": b2_config,
        "conditioning": conditioning,
    }
    try:
        sig = inspect.signature(invoker)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "engine" in sig.parameters or has_var_kw:
            kwargs["engine"] = engine
        if retake_at_sec is not None and ("retake_at_sec" in sig.parameters or has_var_kw):
            kwargs["retake_at_sec"] = retake_at_sec
        if "strict_neural" in sig.parameters or has_var_kw:
            kwargs["strict_neural"] = bool(strict_neural)
        if "remix_strength" in sig.parameters or has_var_kw:
            kwargs["remix_strength"] = float(remix_strength)
        if "lora_adapter_name" in sig.parameters or has_var_kw:
            kwargs["lora_adapter_name"] = lora_adapter_name
        if "lora_scale" in sig.parameters or has_var_kw:
            kwargs["lora_scale"] = float(lora_scale)
    except (TypeError, ValueError):
        pass
    return invoker(**kwargs)


def run_cli_orchestration(
    *,
    filename: str,
    genre: TargetGenre,
    rights_confirmed: bool,
    private_unreleased: bool,
    workload: WorkloadType = "drop_preview_16bar",
    engine: SynthEngineChoice = DEFAULT_SYNTH_ENGINE,
    summary_path: Path = Path("SUMMARY.md"),
    latest_status_path: Path | None = None,
    run_history_path: Path | None = None,
    palettes_json_path: Path | None = None,
    tutorial_youtube_url: str = "",
    flow_music_source_url: str = "",
    main_drive_file_id: str = "",
    reference_cluster_json: str = "[]",
    cluster_matchering_enabled: bool = True,
    retake_at_sec: float | str | None = None,
    retake_end_sec: float | str | None = None,
    surgical_source_b2_key: str = "",
    creative_prompt: str = "",
    pre_clean_vocals: bool = False,
    separation_mode: str = "four_stem",
    inpaint_start_sec: float | str | None = None,
    inpaint_end_sec: float | str | None = None,
    save_palette_name: str = "",
    load_palette_id: str = "",
    auto_serato_hotcues: bool = True,
    strict_neural: bool = True,
    remix_strength: float | str = 0.65,
    lora_adapter_name: str = "",
    lora_scale: float | str = 0.75,
    batch_id: str = "",
    abc_score: str = "",
    abc_contour_strategy: ContourStrategy = "core_preserving",
    abc_core_similarity: float = 0.30,
    abc_variation_strength: float = 0.65,
    abc_rhythm_jitter: float = 0.00,
    abc_reharmonize_mode: ReharmonizeMode = "keep_chords",
    abc_ins_track_mode: InsTrackMode = "clear_to_rests",
    abc_seed: int = 42,
    quality_mode: str = "fast",
    auto_apply_taste: bool = True,
    stemfx_transfer: bool = False,
    lavasr_vocal_restore: bool = False,
    universr_pre_restore: bool = False,
    export_dettato_midi: bool = False,
    studio_mode: str = "",
    club_humanizer: bool | None = None,
    club_humanize_stems: bool = False,
    studio_drum_anchor: bool = False,
    enable_v3_daw_resynth: bool = False,
    dj_extended_mix: bool = False,
    export_stems_pack: bool = True,
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    target_bpm: float | str | None = None,
    create_duration_sec: float | None = None,
    remix_from_scratch: bool = False,
    remix_vocal_mode: str = "full_acapella",
    remix_vocal_gain_db: float = 0.0,
    remix_vocal_drop_stop: bool = True,
    sculpt_action: str = "",
    sculpt_note: str = "",
    parent_job_id: str = "",
    stem_gains_db: Mapping[str, float] | None = None,
    extra_bass_punch: bool = False,
    extra_dub_space: bool = False,
    parent_drop2_sec: float | None = None,
    allow_noncommercial_private_prep: bool = False,
    lyrics: str = "",
    lyria_previous_interaction_id: str = "",
    taste_memory_path: Path | None = None,
    require_live: bool = False,
    env: Mapping[str, str] | None = None,
    drive_client: GoogleDriveBYOSClient | None = None,
    b2_client: B2StagingClient | None = None,
    hive_mind_store: HiveMindStore | None = None,
    tutorial_extractor: TutorialVisionExtractor | None = None,
    gemini_critic: GeminiAudioCritic | None = None,
    cluster_gemini_client: Any = None,
    lyria_client: Any = None,
    modal_synth_invoker: Callable[..., Mapping[str, Any]] | None = None,
    modal_roformer_invoker: Callable[..., Mapping[str, Any]] | None = None,
    modal_inpaint_invoker: Callable[..., Mapping[str, Any]] | None = None,
    modal_clap2_invoker: Callable[..., Mapping[str, Any]] | None = None,
    modal_monthly_spend_usd: float = 0.0,
    modal_timeout_sec: float | None = None,
    swarm_deps: SwarmDependencies | None = None,
    scratch_base_dir: Path | None = None,
    lease_owner: str = "github-actions-orchestrator",
) -> OrchestratorRunResult:
    """Execute live cloud pipeline when live env/clients exist, else offline deterministic mode."""
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Wave 29: Compile Live Song Sculptor plan whenever producer tunes an existing take/idea
    active_sculpt_plan: SongSculptPlan | None = None
    parsed_sculpt_gains = parse_stem_gains_db(stem_gains_db)
    has_sculpt_request = bool(
        str(sculpt_action or "").strip()
        or str(sculpt_note or "").strip()
        or any(abs(v) >= 0.05 for v in parsed_sculpt_gains.values())
        or extra_bass_punch
        or extra_dub_space
    )
    if has_sculpt_request:
        active_sculpt_plan = compile_sculpt_plan(
            sculpt_action=sculpt_action,
            sculpt_note=sculpt_note,
            parent_job_id=parent_job_id,
            parent_filename=filename,
            source_drive_file_id=main_drive_file_id,
            stem_gains_db=parsed_sculpt_gains,
            extra_bass_punch=extra_bass_punch,
            extra_dub_space=extra_dub_space,
            parent_drop2_sec=parent_drop2_sec,
            parent_duration_sec=create_duration_sec,
            explicit_retake_sec=(
                float(retake_at_sec)
                if (retake_at_sec is not None and str(retake_at_sec).strip() != "")
                else None
            ),
        )
        if active_sculpt_plan.resolved_engine_override == "magenta_rt3_layer":
            engine = "magenta_rt3_layer"
        elif active_sculpt_plan.resolved_engine_override == "ace_step_15_xl_base":
            engine = "ace_step_15_xl_base"
        if active_sculpt_plan.resolved_mrt3_role:
            creative_prompt = (
                f"{creative_prompt}. Overdub target role: {active_sculpt_plan.resolved_mrt3_role}"
                if creative_prompt.strip()
                else f"Overdub target role: {active_sculpt_plan.resolved_mrt3_role}"
            )
        if active_sculpt_plan.resolved_remix_from_scratch:
            remix_from_scratch = True
        if (
            active_sculpt_plan.resolved_retake_at_sec is not None
            and not str(retake_at_sec or "").strip()
        ):
            retake_at_sec = str(active_sculpt_plan.resolved_retake_at_sec)
        if active_sculpt_plan.resolved_melodic_density and not melodic_density:
            melodic_density = active_sculpt_plan.resolved_melodic_density
        if not active_sculpt_plan.skip_neural_synth and active_sculpt_plan.resolved_remix_strength:
            remix_strength = active_sculpt_plan.resolved_remix_strength
        if active_sculpt_plan.compiled_prompt_delta:
            creative_prompt = (
                f"{creative_prompt}. {active_sculpt_plan.compiled_prompt_delta}"
                if creative_prompt.strip()
                else active_sculpt_plan.compiled_prompt_delta
            )
        if active_sculpt_plan.skip_neural_synth or active_sculpt_plan.has_nonzero_stem_gains():
            club_humanizer = True
            club_humanize_stems = True
    source_env = env if env is not None else os.environ
    readiness = inspect_live_readiness(source_env)
    readiness_line = format_live_readiness(
        readiness,
        injected_drive=drive_client is not None,
        injected_b2=b2_client is not None,
        injected_neon=hive_mind_store is not None,
    )
    resolved_latest_path, resolved_history_path = _resolve_telemetry_paths(
        summary_path,
        latest_status_path=latest_status_path,
        run_history_path=run_history_path,
    )
    resolved_palettes_path = _resolve_palettes_json_path(
        summary_path,
        palettes_json_path=palettes_json_path,
    )
    palette_store = SoundPaletteStore(json_path=resolved_palettes_path, env=source_env)
    cleaned_flow_url: str | None = flow_music_source_url.strip() or None
    cleaned_main_drive_id: str = main_drive_file_id.strip()
    cleaned_lora_adapter: str = lora_adapter_name.strip()
    cleaned_batch_id: str | None = batch_id.strip() or None
    resolved_quality_mode, resolved_num_candidates, _ = _resolve_quality_mode(quality_mode)
    resolved_inference_steps = _resolve_engine_inference_steps(engine, resolved_quality_mode)
    raw_remix_strength_str = str(remix_strength).strip()
    resolved_remix_strength = _parse_clamped_float(
        remix_strength, default=0.65, min_value=0.15, max_value=0.95
    )
    phase_timer = _PhaseTimer()
    learned_profile = LearnedProducerProfile()
    if taste_memory_path is not None and taste_memory_path.is_file():
        with contextlib.suppress(Exception):
            learned_profile = TasteMemoryStore(
                json_path=taste_memory_path, dsn=""
            ).get_learned_profile()
    else:
        default_learned_path = (
            DEFAULT_LEARNED_PROFILE_PATH
            if summary_path == Path("SUMMARY.md")
            else summary_path.parent / "docs" / "taste_profile_learned.json"
        )
        if default_learned_path.is_file():
            learned_profile = load_learned_taste_profile(default_learned_path)
    default_crate_dna_path = (
        DEFAULT_CRATE_DNA_PATH
        if summary_path == Path("SUMMARY.md")
        else summary_path.parent / "docs" / "crate_dna.json"
    )
    crate_dna_profile = load_crate_dna(default_crate_dna_path)
    resolved_lora_scale = _parse_clamped_float(
        lora_scale, default=0.75, min_value=0.0, max_value=1.0
    )
    active_staging_provider = (
        b2_client.provider if b2_client is not None else readiness.staging_provider
    )
    parsed_retake_sec = _parse_optional_retake_sec(retake_at_sec)
    raw_retake_end_sec = _parse_optional_nonneg_sec(retake_end_sec, field_name="retake_end_sec")
    parsed_retake_end_sec: float | None = (
        round(raw_retake_end_sec, 2)
        if (
            parsed_retake_sec is not None
            and raw_retake_end_sec is not None
            and raw_retake_end_sec > parsed_retake_sec + 1.0
        )
        else None
    )
    cleaned_surgical_source_b2_key = str(surgical_source_b2_key or "").strip()
    parsed_inpaint_start = _parse_optional_nonneg_sec(
        inpaint_start_sec, field_name="inpaint_start_sec"
    )
    parsed_inpaint_end = _parse_optional_nonneg_sec(inpaint_end_sec, field_name="inpaint_end_sec")
    if (
        parsed_inpaint_start is not None
        and parsed_inpaint_end is not None
        and parsed_inpaint_start >= parsed_inpaint_end
    ):
        raise ValueError(
            f"inpaint_start_sec ({parsed_inpaint_start}) must be < "
            f"inpaint_end_sec ({parsed_inpaint_end})"
        )
    parsed_cluster_specs = parse_reference_cluster_json(reference_cluster_json)
    loaded_palette_summary: dict[str, Any] | None = None
    if not parsed_cluster_specs and load_palette_id.strip():
        loaded_pal = palette_store.get_palette(load_palette_id.strip())
        if loaded_pal is not None and loaded_pal.references:
            parsed_cluster_specs = parse_reference_cluster_json(json.dumps(loaded_pal.references))
            loaded_palette_summary = loaded_pal.to_dict()
    b2_staged_bytes = 0
    b2_egress_bytes = 0

    router = ZeroDollarComputeRouter()
    decision = router.route(workload)
    track_id = uuid4()
    job_id = uuid4()
    ticket = apply_route_to_ticket(
        JobTicket(
            job_id=job_id,
            track_id=track_id,
            status=decision.ticket_status,
            compute_tier=decision.compute_tier,
            estimated_cost_usd=0.0,
        ),
        decision,
    )

    canonical_tutorial_url: str | None = None
    cleaned_tutorial = tutorial_youtube_url.strip()
    if cleaned_tutorial:
        try:
            canonical_tutorial_url = validate_youtube_url(cleaned_tutorial)
        except Exception as exc:
            err_msg = sanitize_error_message(exc, source_env)
            _write_failure_summary(
                summary_path=summary_path,
                latest_status_path=resolved_latest_path,
                run_history_path=resolved_history_path,
                ticket=ticket,
                route_decision=decision,
                execution_mode="live" if require_live else "offline_dry_run",
                live_readiness=readiness_line,
                readiness=readiness,
                error_message=err_msg,
                filename=filename,
                target_genre=genre,
                rights_confirmed=rights_confirmed,
                private_unreleased=private_unreleased,
                flow_music_source_url=cleaned_flow_url,
                engine_requested=engine,
                started_utc=started_utc,
                injected_drive=drive_client is not None,
                injected_b2=b2_client is not None,
                injected_neon=hive_mind_store is not None,
                env=source_env,
            )
            raise

    injected_live = (
        drive_client is not None and b2_client is not None and hive_mind_store is not None
    )
    live_mode = injected_live or readiness.core_live_ready

    if not live_mode:
        if require_live:
            missing_names = ", ".join(readiness.missing_core_vars)
            err = LiveConfigurationError(
                f"Live mode required (--require-live) but required cloud credentials are "
                f"missing: {missing_names}. Ensure GitHub Actions Repository Secrets are set."
            )
            _write_failure_summary(
                summary_path=summary_path,
                latest_status_path=resolved_latest_path,
                run_history_path=resolved_history_path,
                ticket=ticket,
                route_decision=decision,
                execution_mode="live",
                live_readiness=readiness_line,
                readiness=readiness,
                error_message=sanitize_error_message(err, source_env),
                filename=filename,
                target_genre=genre,
                rights_confirmed=rights_confirmed,
                private_unreleased=private_unreleased,
                tutorial_youtube_url=canonical_tutorial_url,
                flow_music_source_url=cleaned_flow_url,
                engine_requested=engine,
                started_utc=started_utc,
                env=source_env,
            )
            raise err

        offline_sound_cluster: dict[str, Any] | None = None
        if parsed_cluster_specs:
            offline_refs = [
                {
                    "filename": spec.filename,
                    "drive_file_id": spec.drive_file_id,
                    "weight": round(float(spec.weight), 4),
                }
                for spec in parsed_cluster_specs
            ]
            offline_sound_cluster = {
                "references": offline_refs,
                "target_bpm": None,
                "target_key_camelot": None,
                "target_swing_ratio": None,
                "target_lufs": None,
                "matchering_applied": False,
                "matchering_note": (
                    "deferred (offline_dry_run)" if cluster_matchering_enabled else "disabled"
                ),
                "blueprint": (
                    f"Offline Sound Cluster palette queued with {len(offline_refs)} weighted "
                    "reference track(s); connect live Drive/B2/Neon for full DSP + Matchering 2.0."
                ),
                "blueprint_source": "offline_dry_run",
                "cluster_match_score": None,
            }

        offline_inpaint_window: dict[str, Any] | None = None
        if (
            engine == "stable_audio_3_inpaint"
            and parsed_inpaint_start is not None
            and parsed_inpaint_end is not None
        ):
            offline_inpaint_window = {
                "start_sec": parsed_inpaint_start,
                "end_sec": parsed_inpaint_end,
                "model_mode": "offline_dry_run",
                "b2_output_key": None,
            }

        offline_saved_palette: dict[str, Any] | None = loaded_palette_summary
        if save_palette_name.strip() and offline_sound_cluster is not None:
            saved_pal = palette_store.upsert_palette(
                name=save_palette_name.strip(),
                target_genre=genre,
                references=offline_sound_cluster["references"],
                cluster_dna={
                    "target_bpm": None,
                    "target_key_camelot": None,
                    "target_swing_ratio": None,
                    "target_lufs": None,
                    "spectral_band_profile": [0.3333, 0.3333, 0.3334],
                },
                blueprint=str(offline_sound_cluster.get("blueprint") or ""),
            )
            offline_saved_palette = saved_pal.to_dict()

        offline_filename = filename.strip() or f"original_{genre}.wav"
        manifest = TrackManifest(
            track_id=track_id,
            source_drive_file_id=cleaned_main_drive_id or f"dispatch:{offline_filename}",
            source_sha256="0" * 64,
            original_filename=offline_filename,
            staging_b2_key=f"staging/{track_id}/{offline_filename}",
            duration_sec=180.0,
            rights_attestation_confirmed=rights_confirmed,
            is_private_unreleased=private_unreleased,
            target_genre=genre,
        )
        offline_neural_exec = build_neural_execution_telemetry(
            mode="dsp_only",
            is_fallback=False,
            checkpoint="",
            fallback_reason=None,
            remix_strength=resolved_remix_strength,
            lora_adapter_name=cleaned_lora_adapter or None,
        )
        return run_orchestrated_job(
            manifest=manifest,
            workload=workload,
            summary_path=summary_path,
            latest_status_path=resolved_latest_path,
            run_history_path=resolved_history_path,
            tutorial_youtube_url=canonical_tutorial_url,
            flow_music_source_url=cleaned_flow_url,
            engine=engine,
            execution_mode="offline_dry_run",
            live_readiness=readiness_line,
            readiness_report=readiness,
            neural_execution=offline_neural_exec,
            batch_id=cleaned_batch_id,
            staging_provider=active_staging_provider,
            sound_cluster=offline_sound_cluster,
            retake_at_sec=parsed_retake_sec,
            inpaint_window=offline_inpaint_window,
            saved_palette=offline_saved_palette,
            b2_egress_guard=_build_b2_egress_guard(staging_provider=active_staging_provider),
            job_id=job_id,
            env=source_env,
        )

    # Live cloud execution mode
    owns_drive = drive_client is None
    owns_store = hive_mind_store is None
    resolved_drive: GoogleDriveBYOSClient | None = drive_client
    resolved_b2: B2StagingClient | None = b2_client
    resolved_store: HiveMindStore | None = hive_mind_store
    lease_acquired = False
    manifest_for_summary: TrackManifest | None = None
    dsp_report_for_summary: DSPAnalysisReport | None = None
    verdict_for_summary: CriticVerdict | None = None
    sound_cluster_for_summary: dict[str, Any] | None = None
    hotcues_for_summary: list[dict[str, Any]] = []
    stems_artifacts_for_summary: dict[str, Any] | None = None
    inpaint_window_for_summary: dict[str, Any] | None = None
    saved_palette_for_summary: dict[str, Any] | None = loaded_palette_summary
    candidate_ranking_for_summary: dict[str, Any] | None = None
    taste_brain_for_summary: dict[str, Any] | None = None
    stemfx_telemetry_for_summary: dict[str, Any] | None = None
    universr_telemetry_for_summary: dict[str, Any] | None = None
    dettato_midi_telemetry_for_summary: dict[str, Any] | None = None
    neural_synth_note: str | None = None
    neural_synth_status: str | None = None
    neural_synth_mode: str | None = None
    neural_synth_gpu: str | None = None
    neural_synth_elapsed_sec: float | None = None
    neural_execution_for_summary: dict[str, Any] = build_neural_execution_telemetry(
        mode="dsp_only",
        is_fallback=False,
        checkpoint="",
        fallback_reason=None,
        remix_strength=resolved_remix_strength,
        lora_adapter_name=cleaned_lora_adapter or None,
    )
    engine_used: str = engine
    gemini_critic_fallback_note: str | None = None
    resolved_modal_timeout_sec = (
        float(modal_timeout_sec)
        if modal_timeout_sec is not None
        else resolve_modal_remote_timeout_sec(source_env)
    )

    try:
        # 1. Enforce rights attestation gate before any Drive download or B2 upload
        rights_filename = filename.strip() or f"original_{genre}.wav"
        enforce_rights_attestation(
            {
                "track_id": str(track_id),
                "source_drive_file_id": "pending-lookup",
                "source_sha256": "0" * 64,
                "original_filename": rights_filename,
                "staging_b2_key": f"staging/{track_id}/{rights_filename}",
                "duration_sec": 1.0,
                "rights_attestation_confirmed": rights_confirmed,
                "is_private_unreleased": private_unreleased,
                "target_genre": genre,
            }
        )

        # 2. Initialize cloud clients (auto-resolves Audio-swarm -> Input/Output when IDs omitted)
        if resolved_drive is None:
            resolved_drive = GoogleDriveBYOSClient.from_env(source_env)
        if resolved_b2 is None:
            if readiness.staging_provider == "modal_volume":
                vol_name = (
                    source_env.get("MODAL_STAGING_VOLUME_NAME") or DEFAULT_MODAL_STAGING_VOLUME
                ).strip() or DEFAULT_MODAL_STAGING_VOLUME
                resolved_b2 = B2StagingClient(
                    B2Config.modal_volume(vol_name),
                    env=source_env,
                )
            else:
                resolved_b2 = B2StagingClient(B2Config.from_env(source_env))
        active_staging_provider = resolved_b2.provider
        if resolved_store is None:
            resolved_store = HiveMindStore.from_env(source_env)

        gdrive_server = GDriveBYOSMCPServer(
            resolved_drive,
            resolved_b2,
            scratch_base_dir=scratch_base_dir,
        )

        # Validate Modal token pair upfront if Modal engine selected & configured (never logs)
        if engine == "dsp_master_only":
            neural_synth_status = "skipped"
            neural_synth_mode = "dsp_master_only"
            neural_synth_note = (
                "skipped (engine=dsp_master_only; 0 GPU seconds — executed live DSP analysis, "
                "club Mid/Side mastering, and Serato DJ tagging)"
            )
        elif engine == "symbolic_music_skill":
            neural_synth_status = "completed"
            neural_synth_mode = "symbolic_music_skill_cpu"
            neural_synth_note = (
                "completed (symbolic_music_skill CPU; 0 GPU seconds — groove-locked MIDI & stems)"
            )
        elif engine in ("lyria_4", "lyria_35"):
            if readiness.modal_ready:
                load_modal_credentials_from_env(source_env)
            neural_synth_status = "queued"
            neural_synth_mode = f"google_{engine}_api"
            neural_synth_note = f"queued ({engine} Paid Gemini API)"
        elif readiness.modal_ready:
            load_modal_credentials_from_env(source_env)
        else:
            neural_synth_status = "deferred"
            neural_synth_note = (
                "deferred (Modal GPU credentials not set; executed live DSP analysis, "
                "club Mid/Side mastering, and Serato DJ tagging)"
            )

        # 3. Connect to Neon Postgres, apply schema.sql idempotently, seed genre_recipes.json
        resolved_store.apply_schema()
        resolved_store.seed_genre_recipes()

        # Persist initial `queued` JobTicket and acquire atomic TTL lease
        ticket = resolved_store.upsert_job_ticket(ticket)
        leased = resolved_store.acquire_lease(ticket.job_id, lease_owner, ttl_seconds=600)
        if leased is not None:
            ticket = leased
            lease_acquired = True

        # Optional Tutorial Vision recipe extraction
        priority_recipes: list[GenreRecipe] = []
        if canonical_tutorial_url is not None and (
            tutorial_extractor is not None or readiness.gemini_ready
        ):
            if tutorial_extractor is not None:
                extractor = tutorial_extractor
            else:
                extractor = TutorialVisionExtractor(
                    gemini_client=GoogleGenAIVideoClient(
                        api_key=resolve_gemini_api_key(source_env)
                    ),
                    hive_mind_store=resolved_store,
                    model=resolve_gemini_vision_model(source_env),
                )
            extracted_recipe = extractor.extract_recipe(
                canonical_tutorial_url,
                target_genre=genre,
                persist=True,
            )
            priority_recipes.append(extracted_recipe)

        # 4. Resolve input track OR enter Zero-Input Create Original (text-to-music) mode
        zero_input_create = _is_zero_input_create_request(
            engine=engine,
            filename=filename,
            main_drive_file_id=cleaned_main_drive_id,
            studio_mode=studio_mode,
        )
        if zero_input_create:
            drive_file_id = "create-from-scratch"
            matched_name = filename.strip() or f"original_{genre}.wav"
            staging_b2_key = ""
        elif cleaned_main_drive_id:
            drive_file_id = cleaned_main_drive_id
            matched_name = filename.strip() or f"{cleaned_main_drive_id}.wav"
            with contextlib.suppress(Exception):
                meta_entry = resolved_drive.get_file_metadata(cleaned_main_drive_id)
                if meta_entry.name.strip():
                    matched_name = meta_entry.name
            safe_b2_filename = sanitize_b2_key_segment(matched_name, fallback="track.wav")
            staging_b2_key = f"staging/{track_id}/{safe_b2_filename}"
        else:
            entries = gdrive_server.list_input_tracks()
            try:
                matched = _find_input_track_entry(entries, filename)
                drive_file_id = str(matched["file_id"])
                matched_name = str(matched["name"])
                safe_b2_filename = sanitize_b2_key_segment(matched_name, fallback="track.wav")
                staging_b2_key = f"staging/{track_id}/{safe_b2_filename}"
            except FileNotFoundError:
                is_legacy_placeholder = (
                    engine in _ZERO_INPUT_CREATE_ENGINES
                    and filename.strip().lower() == f"original_{genre}.wav"
                )
                if not is_legacy_placeholder:
                    raise
                zero_input_create = True
                drive_file_id = "create-from-scratch"
                matched_name = filename.strip() or f"original_{genre}.wav"
                staging_b2_key = ""

        safe_b2_stem = sanitize_b2_key_segment(Path(matched_name).stem, fallback="track")

        with ScratchWorkspace(job_id, base_dir=scratch_base_dir) as ws:
            if zero_input_create:
                # Zero-input Create Original: skip Drive /Input download & B2 source staging
                wav_path = ws.path("input", "no_source_audio.wav")
                sample_rate = 48000
                if engine == "symbolic_music_skill":
                    default_create_dur = 32.0
                elif engine in ("ace_music_v1_flash", "lyria_4", "lyria_35"):
                    default_create_dur = 120.0 if resolved_quality_mode == "fast" else 156.0
                elif engine in (
                    "ace_step_15_xl_sft",
                    "ace_step_15_xl_base",
                    "humaneness_jukebox_12",
                ):
                    # 136s (~76 bars at 134 BPM): full natural record arc well inside L4 560s budget
                    default_create_dur = 115.0 if resolved_quality_mode == "fast" else 136.0
                else:
                    default_create_dur = 120.0 if resolved_quality_mode == "fast" else 144.0
                if create_duration_sec is not None:
                    duration_sec = max(20.0, min(300.0, float(create_duration_sec)))
                else:
                    duration_sec = default_create_dur
                sha256_hex = hashlib.sha256(
                    f"create:{genre}:{creative_prompt}:{job_id}".encode()
                ).hexdigest()
            else:
                # 5. Download from Drive /Input and stage raw source to Backblaze B2
                local_raw = ws.path("input", matched_name)
                downloaded_path, sha256_hex = resolved_drive.download_track(
                    drive_file_id,
                    local_raw,
                    rights_attestation_confirmed=rights_confirmed,
                )
                if downloaded_path.is_file():
                    b2_staged_bytes += int(downloaded_path.stat().st_size)
                resolved_b2.upload_file(
                    downloaded_path,
                    staging_b2_key,
                    metadata={
                        "track_id": str(track_id),
                        "source_sha256": sha256_hex,
                    },
                )

                # 6. Decode .mp3/.wav/.aiff cleanly to 48 kHz stereo PCM WAV via ffmpeg
                wav_path, sample_rate, duration_sec = _decode_to_48k_stereo_wav(
                    downloaded_path,
                    ws.path("input", f"{Path(matched_name).stem}_48k.wav"),
                )

                # 6a. Optional UniverSR 48 kHz full-mix super-resolution pre-restore (CC-BY 4.0)
                if universr_pre_restore:
                    restored_wav = ws.path("input", f"{Path(matched_name).stem}_universr_48k.wav")
                    uni_res = restore_full_mix_universr(wav_path, restored_wav)
                    if uni_res.applied and restored_wav.is_file():
                        wav_path = restored_wav
                        sample_rate = uni_res.output_sample_rate
                        restored_b2_key = f"staging/{track_id}/{safe_b2_stem}_universr.wav"
                        resolved_b2.upload_file(
                            restored_wav,
                            restored_b2_key,
                            content_type="audio/wav",
                            metadata={"track_id": str(track_id), "universr_mode": uni_res.mode},
                        )
                        b2_staged_bytes += int(restored_wav.stat().st_size)
                        staging_b2_key = restored_b2_key
                    universr_telemetry_for_summary = uni_res.to_dict()

            manifest = TrackManifest(
                track_id=track_id,
                source_drive_file_id=drive_file_id,
                source_sha256=sha256_hex,
                original_filename=matched_name,
                staging_b2_key=staging_b2_key or f"create/{track_id}/{matched_name}",
                sample_rate=sample_rate,
                duration_sec=duration_sec,
                rights_attestation_confirmed=rights_confirmed,
                is_private_unreleased=private_unreleased,
                target_genre=genre,
            )
            manifest_for_summary = manifest

            # If a caller explicitly injected custom SwarmDependencies, delegate to LangGraph swarm
            if swarm_deps is not None:
                if lease_acquired:
                    resolved_store.release_lease(ticket.job_id, lease_owner)
                    lease_acquired = False
                return run_orchestrated_job(
                    manifest=manifest,
                    source_audio_path=wav_path if wav_path.is_file() else None,
                    workload=workload,
                    swarm_deps=swarm_deps,
                    hive_mind_store=resolved_store,
                    gdrive_server=gdrive_server,
                    summary_path=summary_path,
                    latest_status_path=resolved_latest_path,
                    run_history_path=resolved_history_path,
                    tutorial_youtube_url=canonical_tutorial_url,
                    flow_music_source_url=cleaned_flow_url,
                    engine=engine,
                    execution_mode="live",
                    live_readiness=readiness_line,
                    readiness_report=readiness,
                    job_id=job_id,
                    env=source_env,
                )

            phase_timer.mark("setup_and_ingest")

            # 7. Real DSP Analysis (status: queued -> analyzing)
            ticket = resolved_store.upsert_job_ticket(
                ticket.model_copy(update={"status": "analyzing"})
            )
            source_dsp_report = (
                _build_zero_input_dsp_report(genre)
                if zero_input_create
                else analyze_track(wav_path)
            )
            dsp_report_for_summary = source_dsp_report
            selected_recipe = _select_live_genre_recipe(
                genre,
                source_dsp_report,
                hive_mind_store=resolved_store,
                priority_recipes=priority_recipes,
            )

            # 7a-0. Personal Crate Sound DNA (auto-calibrate from Drive /References if absent,
            #       or upgrade existing DSP-only DNA with live GPU CLAP2-L centroid when ready)
            active_crate_dna = crate_dna_profile.for_genre(genre)
            crate_modal_policy = load_modal_policy()
            can_live_clap2_crate = bool(
                readiness.modal_ready
                and modal_synth_invoker is None
                and modal_roformer_invoker is None
                and modal_monthly_spend_usd < crate_modal_policy.soft_cap_usd
                and resolved_b2 is not None
            )
            has_references_folder = False
            if resolved_drive is not None and hasattr(
                resolved_drive, "resolve_references_folder_id"
            ):
                with contextlib.suppress(Exception):
                    has_references_folder = bool(
                        resolved_drive.resolve_references_folder_id(create_if_missing=False)
                    )
            needs_crate_calibration = active_crate_dna is None or (
                can_live_clap2_crate
                and has_references_folder
                and not active_crate_dna.clap2_centroid
            )
            if (
                needs_crate_calibration
                and resolved_drive is not None
                and hasattr(resolved_drive, "list_reference_tracks")
                and (drive_client is None or readiness.drive_ready)
            ):
                clap2_crate_extractor: Callable[[Sequence[Path]], Sequence[float] | None] | None = (
                    None
                )
                if can_live_clap2_crate and has_references_folder:
                    crate_b2_cfg = {
                        "endpoint_url": resolved_b2.config.endpoint_url,
                        "bucket_name": resolved_b2.config.bucket_name,
                        "access_key_id": resolved_b2.config.access_key_id,
                        "secret_access_key": resolved_b2.config.secret_access_key,
                        "region_name": resolved_b2.config.region_name,
                        "provider": resolved_b2.config.provider,
                    }

                    def _extract_crate_clap2_centroid(
                        ref_paths: Sequence[Path],
                    ) -> list[float] | None:
                        tmp_ex_dir = ws.path("scratch", f"crate_clap2_{genre}")
                        staged_keys: list[str] = []
                        try:
                            for idx, rp in enumerate(ref_paths[:6]):
                                ex_wav = tmp_ex_dir / f"crate_{idx:02d}.wav"
                                prepared = _prepare_compact_clap2_excerpt(rp, ex_wav)
                                b2_k = f"clap2/{track_id}/crate_{genre}_{idx:02d}.wav"
                                resolved_b2.upload_file(prepared, b2_k, content_type="audio/wav")
                                staged_keys.append(b2_k)
                            if not staged_keys:
                                return None
                            res_emb = _invoke_modal_extract_clap2_embeddings(
                                b2_audio_keys=staged_keys,
                                b2_config=crate_b2_cfg,
                                env=source_env,
                                timeout_sec=120.0,
                            )
                            raw_c = res_emb.get("centroid")
                            if isinstance(raw_c, list) and raw_c:
                                return [float(v) for v in raw_c]
                            return None
                        except Exception:
                            return None
                        finally:
                            shutil.rmtree(tmp_ex_dir, ignore_errors=True)

                    clap2_crate_extractor = _extract_crate_clap2_centroid

                with contextlib.suppress(Exception):
                    calibrated_genre_dna = calibrate_crate_dna_from_drive(
                        resolved_drive,
                        genre=genre,
                        max_tracks=6,
                        rights_attestation_confirmed=rights_confirmed,
                        clap2_embeddings_extractor=clap2_crate_extractor,
                    )
                    merged_crate_genres = dict(crate_dna_profile.genres)
                    merged_crate_genres[calibrated_genre_dna.genre] = calibrated_genre_dna
                    crate_dna_profile = CrateDNAProfile(
                        schema_version="1.0",
                        updated_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        genres=merged_crate_genres,
                    )
                    save_crate_dna(crate_dna_profile, default_crate_dna_path)
                    active_crate_dna = calibrated_genre_dna
                    phase_timer.mark(
                        "crate_dna_calibrate",
                        detail=(
                            f"tracks={calibrated_genre_dna.track_count},"
                            f"bpm={calibrated_genre_dna.target_bpm},"
                            f"clap2_dim={len(calibrated_genre_dna.clap2_centroid)}"
                        ),
                    )
            active_crate_dict: dict[str, Any] | None = (
                active_crate_dna.to_dict() if active_crate_dna is not None else None
            )

            # 7a. Optional Sound Cluster ("Mimic Palette") multi-reference analysis
            cluster_analysis: SoundClusterAnalysis | None = None
            reference_groove_profile_json_val: str | None = None
            if parsed_cluster_specs:
                cluster_analysis = analyze_sound_cluster(
                    parsed_cluster_specs,
                    workspace=ws,
                    drive_client=resolved_drive,
                    rights_attestation_confirmed=rights_confirmed,
                    target_genre=genre,
                    is_private_unreleased=private_unreleased,
                    env=source_env,
                    gemini_client=cluster_gemini_client,
                )
                sound_cluster_for_summary = cluster_analysis.to_telemetry_dict(
                    matchering_applied=False,
                    cluster_match_score=None,
                )
                if save_palette_name.strip():
                    saved_pal = palette_store.upsert_palette(
                        name=save_palette_name.strip(),
                        target_genre=genre,
                        references=cluster_analysis.references,
                        cluster_dna=cluster_analysis.cluster_dna,
                        blueprint=cluster_analysis.blueprint,
                    )
                    saved_palette_for_summary = saved_pal.to_dict()
                if cluster_analysis.reference_wavs:
                    with contextlib.suppress(Exception):
                        from packages.orchestrator.groove_analyzer import (
                            extract_reference_groove_profile,
                        )

                        ref_gp = extract_reference_groove_profile(
                            cluster_analysis.reference_wavs,
                            target_genre=genre,
                            bpm_hint=(
                                float(cluster_analysis.cluster_dna.get("target_bpm", 0.0) or 0.0)
                                or None
                            ),
                        )
                        if ref_gp is not None:
                            reference_groove_profile_json_val = json.dumps(ref_gp.to_dict())

            compiled_scaps = compile_taste_scaps_prompt(
                target_genre=genre,
                creative_prompt=creative_prompt,
                source_dsp=source_dsp_report,
                cluster_dna=cluster_analysis.cluster_dna if cluster_analysis is not None else None,
                cluster_blueprint=(
                    cluster_analysis.blueprint if cluster_analysis is not None else ""
                ),
                learned_profile=learned_profile,
                crate_dna=active_crate_dict,
                auto_apply_taste=bool(auto_apply_taste),
                explicit_remix_strength=(
                    None
                    if (auto_apply_taste and raw_remix_strength_str in ("", "0.65"))
                    else resolved_remix_strength
                ),
                explicit_pre_clean_vocals=(
                    True
                    if pre_clean_vocals
                    else (
                        False
                        if (
                            not zero_input_create
                            and not any(
                                cue in (creative_prompt or "").lower()
                                for cue in (
                                    "instrumental",
                                    "no vocal",
                                    "without vocal",
                                    "dub mix",
                                    "beats only",
                                )
                            )
                        )
                        else None
                    )
                ),
                explicit_stemfx_transfer=True if stemfx_transfer else None,
                explicit_lora_adapter=cleaned_lora_adapter,
                lyrics=lyrics,
                vocal_mode=vocal_mode,
                melodic_density=melodic_density,
                explicit_target_bpm=(
                    float(target_bpm)
                    if target_bpm is not None
                    and str(target_bpm).strip() != ""
                    and 60.0 <= float(target_bpm) <= 200.0
                    else None
                ),
            )
            taste_overrides = compiled_scaps.taste_overrides_applied
            if "remix_strength" in taste_overrides:
                resolved_remix_strength = _parse_clamped_float(
                    taste_overrides["remix_strength"],
                    default=resolved_remix_strength,
                    min_value=0.15,
                    max_value=0.95,
                )
            effective_pre_clean_vocals = bool(
                pre_clean_vocals or taste_overrides.get("pre_clean_vocals", False)
            )
            effective_stemfx_transfer = bool(
                stemfx_transfer or taste_overrides.get("stemfx_transfer", False)
            )
            effective_creative_prompt = (
                compiled_scaps.scaps_prompt
                if not extract_abc_from_text(creative_prompt)
                else _merge_cluster_into_prompt(creative_prompt, cluster_analysis)
            )
            phase_timer.mark("dsp_and_prompt")

            # 7b. Pass 4 Audio Surgery & Synthesis (BS-RoFormer, Stable Audio 3 Inpaint,
            #     Symbolic CPU bridge, Live Modal GPU; skipped for dsp_master_only)
            stem_name = Path(matched_name).stem
            master_input_wav = wav_path
            active_b2_source_key = staging_b2_key
            synth_artifacts: dict[str, str] = {"engine_used": engine}
            if reference_groove_profile_json_val:
                synth_artifacts["reference_groove_profile_json"] = reference_groove_profile_json_val
            symbolic_midi_path: Path | None = None
            stem_drive_upload_files: dict[str, Path] = {}
            modal_policy = load_modal_policy()
            b2_worker_cfg = {
                "endpoint_url": resolved_b2.config.endpoint_url,
                "bucket_name": resolved_b2.config.bucket_name,
                "access_key_id": resolved_b2.config.access_key_id,
                "secret_access_key": resolved_b2.config.secret_access_key,
                "region_name": resolved_b2.config.region_name,
                "provider": resolved_b2.config.provider,
            }

            def _run_roformer_pass(
                *,
                source_key: str,
                output_prefix: str,
                mode: str,
            ) -> Mapping[str, Any]:
                if modal_roformer_invoker is not None:
                    rof_kwargs: dict[str, Any] = {
                        "b2_source_key": source_key,
                        "b2_output_prefix": output_prefix,
                        "separation_mode": mode,
                        "b2_config": b2_worker_cfg,
                    }
                    try:
                        sig = inspect.signature(modal_roformer_invoker)
                        has_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if "strict_neural" in sig.parameters or has_var_kw:
                            rof_kwargs["strict_neural"] = bool(strict_neural)
                    except (TypeError, ValueError):
                        pass
                    return modal_roformer_invoker(**rof_kwargs)
                return _invoke_modal_separate_stems(
                    b2_source_key=source_key,
                    b2_output_prefix=output_prefix,
                    separation_mode=mode,
                    b2_config=b2_worker_cfg,
                    strict_neural=bool(strict_neural),
                    env=source_env,
                    timeout_sec=resolved_modal_timeout_sec,
                )

            # Wave 24/25/26/27: From-Scratch Club Remix Engine (Rap -> Speed Garage / Any-Genre)
            scratch_remix_active = False
            scratch_isolated_acapella_wav: Path | None = None
            scratch_aligned_vocal_wav: Path | None = None
            scratch_carved_inst_wav: Path | None = None
            scratch_song_dna_hint = ""
            scratch_consensus_key_musical = ""
            scratch_downbeat_offset_sec: float | None = None
            scratch_target_bpm = float(
                target_bpm
                if (
                    target_bpm is not None
                    and str(target_bpm).strip() != ""
                    and 60.0 <= float(target_bpm) <= 200.0
                )
                else load_producer_taste_profile().bpm_window_for(genre).sweet_spot_bpm
            )
            if (
                remix_from_scratch
                and not zero_input_create
                and engine
                in (
                    "ace_music_v1_flash",
                    "ace_step_15_xl",
                    "ace_step_15_xl_sft",
                    "ace_step_15_xl_base",
                    "humaneness_jukebox_12",
                )
                and (modal_roformer_invoker is not None or readiness.modal_ready)
                and modal_monthly_spend_usd < modal_policy.soft_cap_usd
            ):
                try:
                    ac_prefix = f"stems/{track_id}/scratch_acapella"
                    ac_res: Mapping[str, Any] = {}
                    ac_last_exc: Exception | None = None
                    for ac_mode in (
                        "stem_fission_full_dereverb",
                        "stem_fission_large",
                        "stem_fission_fast",
                        "subroformer_4stem_48k",
                    ):
                        try:
                            ac_res = _run_roformer_pass(
                                source_key=active_b2_source_key,
                                output_prefix=ac_prefix,
                                mode=ac_mode,
                            )
                            voc_check = str(
                                ac_res.get("vocals_b2_key")
                                or (ac_res.get("stems_b2_keys") or {}).get("vocals")
                                or ""
                            )
                            if voc_check:
                                break
                        except Exception as ac_mode_exc:
                            ac_last_exc = ac_mode_exc
                    if not ac_res and ac_last_exc is not None:
                        raise ac_last_exc
                    voc_b2_k = str(
                        ac_res.get("vocals_b2_key")
                        or (ac_res.get("stems_b2_keys") or {}).get("vocals")
                        or ""
                    )
                    if voc_b2_k:
                        local_ac = ws.path("stems", f"{stem_name}_scratch_dry_acapella.wav")
                        resolved_b2.download_file(voc_b2_k, local_ac)
                        if local_ac.is_file() and local_ac.stat().st_size > 256:
                            sz = int(local_ac.stat().st_size)
                            b2_staged_bytes += sz
                            b2_egress_bytes += sz
                            if lavasr_vocal_restore:
                                with contextlib.suppress(Exception):
                                    lava_ac = ws.path("stems", f"{stem_name}_scratch_lavasr.wav")
                                    lava_res = restore_vocal_stem_lavasr(
                                        local_ac, lava_ac, stem_role="vocals"
                                    )
                                    if lava_res.output_path.is_file():
                                        local_ac = lava_res.output_path
                            scratch_isolated_acapella_wav = local_ac
                            scratch_remix_active = True
                            synth_artifacts["scratch_acapella_source_mode"] = str(
                                ac_res.get("model_mode", "stem_fission_fast")
                            )
                            with contextlib.suppress(Exception):
                                if wav_path.is_file():
                                    src_bpm_val = float(source_dsp_report.bpm or 0.0)
                                    song_dna = extract_source_song_dna(
                                        wav_path,
                                        source_bpm=src_bpm_val,
                                        key_musical=str(
                                            getattr(source_dsp_report, "key_musical", "") or ""
                                        ),
                                        acapella_path=local_ac if local_ac.is_file() else None,
                                    )
                                    scratch_song_dna_hint = song_dna.reproduction_prompt_hint
                                    if (
                                        song_dna.consensus_key_musical
                                        and song_dna.consensus_key_confidence >= 0.03
                                    ):
                                        scratch_consensus_key_musical = (
                                            song_dna.consensus_key_musical
                                        )
                                        synth_artifacts["scratch_consensus_key_musical"] = (
                                            song_dna.consensus_key_musical
                                        )
                                        synth_artifacts["scratch_consensus_key_conf"] = (
                                            f"{song_dna.consensus_key_confidence:.4f}"
                                        )
                                    synth_artifacts["scratch_song_dna_chords"] = " -> ".join(
                                        song_dna.chord_progression
                                    )
                                    synth_artifacts["scratch_song_dna_hook_sec"] = (
                                        f"{song_dna.hook_peak_sec:.2f}"
                                    )
                                    synth_artifacts["scratch_song_dna_arc"] = (
                                        song_dna.energy_arc_profile
                                    )
                                    if src_bpm_val > 0.0:
                                        scratch_downbeat_offset_sec = (
                                            detect_source_downbeat_offset_sec(
                                                wav_path, source_bpm=src_bpm_val
                                            )
                                        )
                                        synth_artifacts["scratch_downbeat_offset_sec"] = (
                                            f"{scratch_downbeat_offset_sec:.4f}"
                                        )
                except Exception as scratch_exc:
                    synth_artifacts["scratch_acapella_fallback"] = sanitize_error_message(
                        scratch_exc, source_env
                    )[:220]

            # Optional `--pre-clean-vocals` pass before remix/MRT3 engines
            if (
                effective_pre_clean_vocals
                and not zero_input_create
                and not scratch_remix_active
                and engine
                in (
                    "ace_music_v1_flash",
                    "magenta_rt3_layer",
                    "ace_step_15_xl",
                    "ace_step_15_xl_sft",
                    "ace_step_15_xl_base",
                    "humaneness_jukebox_12",
                )
                and (modal_roformer_invoker is not None or readiness.modal_ready)
                and modal_monthly_spend_usd < modal_policy.soft_cap_usd
            ):
                try:
                    pre_prefix = f"stems/{track_id}/pre_clean"
                    pre_clean_mode = (
                        "stem_fission_full_dereverb"
                        if str(separation_mode or "").startswith("stem_fission")
                        else "dereverb_clean_inst"
                    )
                    pre_res = _run_roformer_pass(
                        source_key=active_b2_source_key,
                        output_prefix=pre_prefix,
                        mode=pre_clean_mode,
                    )
                    clean_inst_key = str(pre_res.get("clean_instrumental_b2_key") or "")
                    if clean_inst_key:
                        active_b2_source_key = clean_inst_key
                        local_clean = ws.path("stems", f"{stem_name}_pre_clean_inst.wav")
                        resolved_b2.download_file(clean_inst_key, local_clean)
                        if local_clean.is_file():
                            sz = int(local_clean.stat().st_size)
                            b2_staged_bytes += sz
                            b2_egress_bytes += sz
                            master_input_wav = local_clean
                        synth_artifacts["pre_clean_vocals_b2_key"] = clean_inst_key
                        synth_artifacts["pre_clean_model_mode"] = str(
                            pre_res.get("model_mode", "bs_roformer_dereverb_gpu")
                        )
                except Exception as pre_exc:
                    synth_artifacts["pre_clean_fallback"] = sanitize_error_message(
                        pre_exc, source_env
                    )

            sculpt_skip_synth = bool(
                active_sculpt_plan is not None and active_sculpt_plan.skip_neural_synth
            )
            if active_sculpt_plan is not None:
                synth_artifacts["sculpt_action"] = active_sculpt_plan.sculpt_action
                if active_sculpt_plan.parent_job_id:
                    synth_artifacts["sculpt_parent_job_id"] = active_sculpt_plan.parent_job_id
                if active_sculpt_plan.sculpt_note:
                    synth_artifacts["sculpt_note"] = active_sculpt_plan.sculpt_note[:200]
            should_invoke_modal_synth = (
                not sculpt_skip_synth
                and engine
                in (
                    "ace_music_v1_flash",
                    "magenta_rt3_layer",
                    "ace_step_15_xl",
                    "ace_step_15_xl_sft",
                    "ace_step_15_xl_base",
                    "humaneness_jukebox_12",
                )
                and (modal_synth_invoker is not None or readiness.modal_ready)
                and decision.compute_tier in ("modal_l4", "modal_a10g", "modal_a100")
            )

            active_songwriter_caption = ""

            if engine == "stem_lab_roformer":
                if modal_roformer_invoker is None and not readiness.modal_ready:
                    neural_synth_status = "deferred"
                    neural_synth_note = (
                        "deferred (Modal GPU credentials not set for stem_lab_roformer; "
                        "continued with live DSP mastering and Serato DJ tagging)"
                    )
                elif modal_monthly_spend_usd >= modal_policy.soft_cap_usd:
                    neural_synth_status = "skipped"
                    neural_synth_note = (
                        f"skipped (Modal spend ${modal_monthly_spend_usd:.2f} reached "
                        f"${modal_policy.soft_cap_usd:.2f} soft cap)"
                    )
                else:
                    ticket = resolved_store.upsert_job_ticket(
                        ticket.model_copy(update={"status": "synthesizing"})
                    )
                    validate_modal_config(
                        ModalWorkerConfig(
                            gpu=modal_policy.default_gpu,
                            monthly_spend_usd=modal_monthly_spend_usd,
                        )
                    )
                    try:
                        roformer_prefix = f"stems/{track_id}/{safe_b2_stem}"
                        rof_res = _run_roformer_pass(
                            source_key=active_b2_source_key,
                            output_prefix=roformer_prefix,
                            mode=separation_mode,
                        )
                        stems_zip_key = str(rof_res.get("stems_zip_b2_key") or "")
                        clean_inst_key = str(rof_res.get("clean_instrumental_b2_key") or "")
                        vocals_key = str(rof_res.get("vocals_b2_key") or "")
                        stems_b2_keys = dict(rof_res.get("stems_b2_keys") or {})

                        if stems_zip_key:
                            zip_local = ws.path("stems", f"{stem_name}_stems.zip")
                            resolved_b2.download_file(stems_zip_key, zip_local)
                            if zip_local.is_file():
                                sz = int(zip_local.stat().st_size)
                                b2_staged_bytes += sz
                                b2_egress_bytes += sz
                                stem_drive_upload_files["stems_zip"] = zip_local
                        if vocals_key:
                            voc_local = ws.path("stems", f"{stem_name}_vocals.wav")
                            resolved_b2.download_file(vocals_key, voc_local)
                            if voc_local.is_file():
                                sz = int(voc_local.stat().st_size)
                                b2_staged_bytes += sz
                                b2_egress_bytes += sz
                                if lavasr_vocal_restore:
                                    with contextlib.suppress(Exception):
                                        voc_restored = ws.path(
                                            "stems", f"{stem_name}_vocals_lavasr_48k.wav"
                                        )
                                        lava_res = restore_vocal_stem_lavasr(
                                            voc_local,
                                            voc_restored,
                                            stem_role="vocals",
                                        )
                                        if lava_res.output_path.is_file():
                                            voc_local = lava_res.output_path
                                            synth_artifacts["lavasr_vocal_restore"] = lava_res.mode
                                stem_drive_upload_files["vocals"] = voc_local
                        if clean_inst_key:
                            inst_local = ws.path("stems", f"{stem_name}_instrumental.wav")
                            resolved_b2.download_file(clean_inst_key, inst_local)
                            if inst_local.is_file():
                                sz = int(inst_local.stat().st_size)
                                b2_staged_bytes += sz
                                b2_egress_bytes += sz
                                stem_drive_upload_files["instrumental"] = inst_local
                                inst_48k, _, _ = _decode_to_48k_stereo_wav(
                                    inst_local,
                                    ws.path("stems", f"{stem_name}_instrumental_48k.wav"),
                                )
                                master_input_wav = inst_48k

                        engine_used = "stem_lab_roformer"
                        neural_synth_gpu = str(rof_res.get("gpu_type", modal_policy.default_gpu))
                        neural_synth_mode = str(rof_res.get("model_mode", "bs_roformer_gpu"))
                        if rof_res.get("elapsed_sec") is not None:
                            neural_synth_elapsed_sec = float(rof_res["elapsed_sec"])
                        rof_is_fallback = bool(
                            rof_res.get("is_fallback", "fallback" in neural_synth_mode.lower())
                        )
                        rof_fb_reason = str(rof_res.get("fallback_reason") or "").strip() or None
                        rof_ckpt = str(rof_res.get("checkpoint") or "")
                        if strict_neural and rof_is_fallback:
                            raise StrictNeuralExecutionError(
                                f"Strict Neural Mode blocked Mid/Side fallback for "
                                f"stem_lab_roformer ({rof_fb_reason or neural_synth_mode}). "
                                "Run 'Warmup Modal Model Weights' workflow."
                            )
                        neural_synth_status = "fallback" if rof_is_fallback else "completed"
                        neural_synth_note = (
                            f"fallback (stem_lab_roformer:{separation_mode} via "
                            f"{neural_synth_mode}: {rof_fb_reason or 'dsp_midside'})"
                            if rof_is_fallback
                            else f"completed (stem_lab_roformer:{separation_mode} "
                            f"via {neural_synth_mode})"
                        )
                        neural_execution_for_summary = build_neural_execution_telemetry(
                            mode="fallback" if rof_is_fallback else "neural",
                            is_fallback=rof_is_fallback,
                            checkpoint=rof_ckpt,
                            fallback_reason=rof_fb_reason,
                            remix_strength=resolved_remix_strength,
                            lora_adapter_name=cleaned_lora_adapter or None,
                        )
                        stems_artifacts_for_summary = {
                            "separation_mode": str(rof_res.get("separation_mode", separation_mode)),
                            "model_mode": neural_synth_mode,
                            "stems_zip_b2_key": stems_zip_key,
                            "clean_instrumental_b2_key": clean_inst_key,
                            "vocals_b2_key": vocals_key,
                            "stems_b2_keys": stems_b2_keys,
                        }
                        synth_artifacts = {
                            "engine_used": "stem_lab_roformer",
                            "separation_mode": str(rof_res.get("separation_mode", separation_mode)),
                            "synth_gpu_type": neural_synth_gpu,
                            "synth_model_mode": neural_synth_mode,
                            "stems_zip_b2_key": stems_zip_key,
                            "clean_instrumental_b2_key": clean_inst_key,
                        }
                    except Exception as rof_exc:
                        sanitized_err = sanitize_error_message(rof_exc, source_env)
                        neural_synth_status = "fallback"
                        neural_synth_note = (
                            f"fallback (BS-RoFormer failed: {sanitized_err}; continued with "
                            "live DSP mastering and Serato DJ tagging)"
                        )
                        neural_execution_for_summary = build_neural_execution_telemetry(
                            mode="fallback",
                            is_fallback=True,
                            checkpoint="",
                            fallback_reason=sanitized_err,
                            remix_strength=resolved_remix_strength,
                            lora_adapter_name=cleaned_lora_adapter or None,
                        )
                        if strict_neural:
                            raise
            elif engine == "stable_audio_3_inpaint":
                eff_start = parsed_inpaint_start if parsed_inpaint_start is not None else 0.0
                eff_end = (
                    parsed_inpaint_end
                    if parsed_inpaint_end is not None
                    else min(duration_sec, eff_start + 8.0)
                )
                if eff_end <= eff_start:
                    eff_end = min(duration_sec, eff_start + max(0.5, duration_sec * 0.25))
                if modal_inpaint_invoker is None and not readiness.modal_ready:
                    neural_synth_status = "deferred"
                    neural_synth_note = (
                        "deferred (Modal GPU credentials not set for stable_audio_3_inpaint; "
                        "continued with live DSP mastering and Serato DJ tagging)"
                    )
                elif modal_monthly_spend_usd >= modal_policy.soft_cap_usd:
                    neural_synth_status = "skipped"
                    neural_synth_note = (
                        f"skipped (Modal spend ${modal_monthly_spend_usd:.2f} reached "
                        f"${modal_policy.soft_cap_usd:.2f} soft cap)"
                    )
                else:
                    ticket = resolved_store.upsert_job_ticket(
                        ticket.model_copy(update={"status": "synthesizing"})
                    )
                    validate_modal_config(
                        ModalWorkerConfig(
                            gpu=modal_policy.default_gpu,
                            monthly_spend_usd=modal_monthly_spend_usd,
                        )
                    )
                    b2_inpaint_out_key = f"synth/{track_id}/{safe_b2_stem}_{genre}_inpaint.wav"
                    try:
                        if modal_inpaint_invoker is not None:
                            inp_res = modal_inpaint_invoker(
                                b2_source_key=active_b2_source_key,
                                b2_output_key=b2_inpaint_out_key,
                                inpaint_start_sec=eff_start,
                                inpaint_end_sec=eff_end,
                                creative_prompt=effective_creative_prompt,
                                target_genre=genre,
                                b2_config=b2_worker_cfg,
                            )
                        else:
                            inp_res = _invoke_modal_inpaint_stable_audio(
                                b2_source_key=active_b2_source_key,
                                b2_output_key=b2_inpaint_out_key,
                                inpaint_start_sec=eff_start,
                                inpaint_end_sec=eff_end,
                                creative_prompt=effective_creative_prompt,
                                target_genre=genre,
                                b2_config=b2_worker_cfg,
                                env=source_env,
                                timeout_sec=resolved_modal_timeout_sec,
                            )
                        returned_inp_key = str(inp_res.get("b2_output_key") or b2_inpaint_out_key)
                        dl_inp = ws.path("synth", f"{stem_name}_{genre}_inpaint_raw.wav")
                        resolved_b2.download_file(returned_inp_key, dl_inp)
                        if dl_inp.is_file():
                            sz = int(dl_inp.stat().st_size)
                            b2_staged_bytes += sz
                            b2_egress_bytes += sz
                        inp_48k, _, _ = _decode_to_48k_stereo_wav(
                            dl_inp,
                            ws.path("synth", f"{stem_name}_{genre}_inpaint_48k.wav"),
                        )
                        master_input_wav = inp_48k
                        engine_used = "stable_audio_3_inpaint"
                        neural_synth_gpu = str(inp_res.get("gpu_type", modal_policy.default_gpu))
                        neural_synth_mode = str(inp_res.get("model_mode", "stable_audio_3_gpu"))
                        if inp_res.get("elapsed_sec") is not None:
                            neural_synth_elapsed_sec = float(inp_res["elapsed_sec"])
                        inp_is_fallback = bool(
                            inp_res.get("is_fallback", "fallback" in neural_synth_mode.lower())
                        )
                        inp_fb_reason = str(inp_res.get("fallback_reason") or "").strip() or None
                        neural_synth_status = "fallback" if inp_is_fallback else "completed"
                        neural_synth_note = (
                            f"completed (stable_audio_3_inpaint [{eff_start:g}s-{eff_end:g}s] "
                            f"via {neural_synth_mode})"
                        )
                        neural_execution_for_summary = build_neural_execution_telemetry(
                            mode="fallback" if inp_is_fallback else "neural",
                            is_fallback=inp_is_fallback,
                            checkpoint=str(inp_res.get("checkpoint") or ""),
                            fallback_reason=inp_fb_reason,
                            remix_strength=resolved_remix_strength,
                            lora_adapter_name=cleaned_lora_adapter or None,
                        )
                        inpaint_window_for_summary = {
                            "start_sec": round(
                                float(inp_res.get("inpaint_start_sec", eff_start)), 3
                            ),
                            "end_sec": round(float(inp_res.get("inpaint_end_sec", eff_end)), 3),
                            "model_mode": neural_synth_mode,
                            "b2_output_key": returned_inp_key,
                        }
                        synth_artifacts = {
                            "engine_used": "stable_audio_3_inpaint",
                            "synth_b2_key": returned_inp_key,
                            "synth_gpu_type": neural_synth_gpu,
                            "synth_model_mode": neural_synth_mode,
                            "inpaint_start_sec": f"{eff_start:g}",
                            "inpaint_end_sec": f"{eff_end:g}",
                        }
                    except Exception as inp_exc:
                        sanitized_err = sanitize_error_message(inp_exc, source_env)
                        neural_synth_status = "fallback"
                        neural_synth_note = (
                            f"fallback (Stable Audio 3 Inpaint failed: {sanitized_err}; "
                            "continued with live DSP mastering and Serato DJ tagging)"
                        )
            elif engine == "symbolic_music_skill":
                cluster_dna = cluster_analysis.cluster_dna if cluster_analysis is not None else {}
                sym_result = render_symbolic_club_arrangement(
                    ws.root / "symbolic",
                    genre=genre,
                    creative_prompt=effective_creative_prompt,
                    target_bpm=(
                        float(cluster_dna["target_bpm"])
                        if "target_bpm" in cluster_dna
                        else source_dsp_report.bpm
                    ),
                    target_key_camelot=(
                        str(cluster_dna["target_key_camelot"])
                        if "target_key_camelot" in cluster_dna
                        else source_dsp_report.key_camelot
                    ),
                    target_swing_ratio=(
                        float(cluster_dna["target_swing_ratio"])
                        if "target_swing_ratio" in cluster_dna
                        else source_dsp_report.swing_ratio_pct
                    ),
                    cluster_blueprint=(
                        cluster_analysis.blueprint if cluster_analysis is not None else None
                    ),
                    export_stems_and_midi=True,
                    duration_sec=min(duration_sec, 32.0),
                )
                master_input_wav = sym_result.mix_wav_path
                symbolic_midi_path = sym_result.midi_path
                synth_artifacts["synth_model_mode"] = "symbolic_music_skill_cpu"
                synth_artifacts["symbolic_bpm"] = f"{sym_result.groove.bpm:.2f}"
                synth_artifacts["symbolic_key_camelot"] = sym_result.groove.key_camelot
            elif engine in ("lyria_4", "lyria_35"):
                ticket = resolved_store.upsert_job_ticket(
                    ticket.model_copy(update={"status": "synthesizing"})
                )
                songwriter_plan: SongwriterPlan = plan_song_blueprint(
                    creative_prompt=creative_prompt or effective_creative_prompt,
                    target_genre=genre,
                    bpm=compiled_scaps.resolved_bpm,
                    key_musical=compiled_scaps.resolved_key_musical,
                    duration_sec=min(duration_sec, 300.0),
                    explicit_lyrics=lyrics,
                    taste_profile=learned_profile,
                    cluster_blueprint=(
                        cluster_analysis.blueprint if cluster_analysis is not None else ""
                    ),
                    is_private_unreleased=private_unreleased,
                    is_remix=not zero_input_create,
                    pre_clean_vocals=effective_pre_clean_vocals,
                    vocal_mode=vocal_mode or compiled_scaps.vocal_mode,
                    melodic_density=melodic_density or compiled_scaps.melodic_density,
                    env=source_env,
                    gemini_client=cluster_gemini_client,
                )
                active_songwriter_caption = songwriter_plan.producer_caption
                synth_artifacts["songwriter_source"] = songwriter_plan.source
                synth_artifacts["vocal_mode"] = songwriter_plan.vocal_mode
                synth_artifacts["melodic_density"] = songwriter_plan.melodic_density
                synth_artifacts["songwriter_caption_chars"] = str(
                    len(songwriter_plan.producer_caption)
                )

                # Lyria 4 allows purely instrumental reference audio only (vocal refs fail
                # PROHIBITED_CONTENT). If a source audio file exists, strip vocals first when
                # Stem Fission is available; otherwise pass primary instrumental reference.
                lyria_ref_wav: Path | None = None
                if (
                    not zero_input_create
                    and wav_path.is_file()
                    and (modal_roformer_invoker is not None or readiness.modal_ready)
                    and modal_monthly_spend_usd < modal_policy.soft_cap_usd
                ):
                    with contextlib.suppress(Exception):
                        inst_res = _run_roformer_pass(
                            source_key=active_b2_source_key,
                            output_prefix=f"stems/{track_id}/lyria_inst_ref",
                            mode="stem_fission_full_dereverb",
                        )
                        inst_b2 = str(inst_res.get("clean_instrumental_b2_key") or "")
                        if inst_b2:
                            local_inst = ws.path("stems", f"{stem_name}_lyria_inst_ref.wav")
                            resolved_b2.download_file(inst_b2, local_inst)
                            if local_inst.is_file():
                                sz = int(local_inst.stat().st_size)
                                b2_staged_bytes += sz
                                b2_egress_bytes += sz
                                lyria_ref_wav = local_inst

                lyria_out_wav = ws.path("synth", f"{stem_name}_{genre}_{engine}.wav")
                try:
                    lyria_res = synthesize_with_lyria(
                        engine=engine,
                        producer_caption=songwriter_plan.producer_caption,
                        output_wav_path=lyria_out_wav,
                        lyrics_with_tags=songwriter_plan.lyrics_with_tags,
                        is_instrumental=songwriter_plan.is_instrumental,
                        bpm=songwriter_plan.bpm,
                        keyscale=songwriter_plan.keyscale,
                        duration_sec=songwriter_plan.duration_sec,
                        negative_prompt=songwriter_plan.negative_prompt,
                        reference_instrumental_wav=lyria_ref_wav,
                        previous_interaction_id=lyria_previous_interaction_id,
                        env=source_env,
                        client=lyria_client,
                    )
                    lyria_48k, _, _ = _decode_to_48k_stereo_wav(
                        lyria_res.output_wav_path,
                        ws.path("synth", f"{stem_name}_{genre}_{engine}_48k.wav"),
                    )
                    master_input_wav = lyria_48k
                    engine_used = engine
                    neural_synth_gpu = "google_gemini_api"
                    neural_synth_mode = f"google_{engine}_api"
                    neural_synth_elapsed_sec = lyria_res.elapsed_sec
                    neural_synth_status = "completed"
                    neural_synth_note = (
                        f"completed ({lyria_res.model_id}, est ${lyria_res.estimated_cost_usd:.2f})"
                    )
                    neural_execution_for_summary = build_neural_execution_telemetry(
                        mode="neural",
                        is_fallback=False,
                        checkpoint=lyria_res.model_id,
                        fallback_reason=None,
                        remix_strength=resolved_remix_strength,
                        lora_adapter_name=None,
                    )
                    synth_artifacts.update(
                        {
                            "engine_used": engine,
                            "synth_engine_used": engine,
                            "synth_gpu_type": "google_gemini_api",
                            "synth_model_mode": f"google_{engine}_api",
                            "lyria_model_id": lyria_res.model_id,
                            "lyria_interaction_id": lyria_res.interaction_id,
                            "lyria_estimated_cost_usd": f"{lyria_res.estimated_cost_usd:.2f}",
                            "lyria_plan_text": lyria_res.song_plan_text[:1200],
                            "quality_mode": resolved_quality_mode,
                        }
                    )
                except LyriaBillingRequiredError:
                    raise
                except Exception as lyria_exc:
                    if strict_neural:
                        raise StrictNeuralExecutionError(
                            f"Strict Neural Mode rejected {engine} synthesis failure: "
                            f"{sanitize_error_message(lyria_exc, source_env)}"
                        ) from None
                    sanitized_lyria_err = sanitize_error_message(lyria_exc, source_env)
                    neural_synth_status = "fallback"
                    neural_synth_note = (
                        f"fallback ({engine} failed: {sanitized_lyria_err}; continued with "
                        "live DSP mastering and Serato DJ tagging)"
                    )
                    neural_execution_for_summary = build_neural_execution_telemetry(
                        mode="fallback",
                        is_fallback=True,
                        checkpoint=engine,
                        fallback_reason=sanitized_lyria_err,
                        remix_strength=resolved_remix_strength,
                        lora_adapter_name=None,
                    )
            elif should_invoke_modal_synth:
                if modal_monthly_spend_usd >= modal_policy.soft_cap_usd:
                    neural_synth_status = "skipped"
                    neural_synth_note = (
                        f"skipped (Modal spend ${modal_monthly_spend_usd:.2f} reached "
                        f"${modal_policy.soft_cap_usd:.2f} soft cap; continued with live DSP "
                        "mastering and Serato DJ tagging)"
                    )
                else:
                    ticket = resolved_store.upsert_job_ticket(
                        ticket.model_copy(update={"status": "synthesizing"})
                    )
                    target_gpu = (
                        modal_policy.default_gpu
                        if decision.compute_tier == "modal_l4"
                        else modal_policy.fallback_gpu
                    )
                    validate_modal_config(
                        ModalWorkerConfig(
                            gpu=target_gpu,
                            monthly_spend_usd=modal_monthly_spend_usd,
                        )
                    )
                    synth_stage: Any = (
                        "drop_preview_16bar" if workload == "drop_preview_16bar" else "full_render"
                    )
                    contract_engine = resolve_contract_synthesis_engine(engine)
                    if (
                        not zero_input_create
                        and parsed_retake_sec is None
                        and engine
                        in (
                            "ace_step_15_xl_sft",
                            "ace_step_15_xl_base",
                            "ace_step_15_xl",
                            "humaneness_jukebox_12",
                            "ace_music_v1_flash",
                        )
                    ):
                        if create_duration_sec is not None:
                            synth_duration_sec = max(20.0, min(240.0, float(create_duration_sec)))
                        else:
                            if engine in (
                                "ace_step_15_xl_sft",
                                "ace_step_15_xl_base",
                                "humaneness_jukebox_12",
                            ) and (scratch_remix_active or bool(cleaned_lora_adapter)):
                                remix_cap = 136.0
                            else:
                                remix_cap = 150.0 if resolved_quality_mode == "master" else 135.0
                            synth_duration_sec = min(float(duration_sec), remix_cap)
                    else:
                        synth_duration_sec = min(float(duration_sec), 360.0)
                    conditioning = compile_synthesis_conditioning(
                        selected_recipe,
                        source_dsp_report,
                        stage=synth_stage,
                        engine=contract_engine,
                        duration_sec=synth_duration_sec,
                    )
                    scratch_creative_base = creative_prompt or effective_creative_prompt
                    if scratch_remix_active and scratch_song_dna_hint:
                        scratch_creative_base = (
                            f"{scratch_creative_base}. {scratch_song_dna_hint}"
                            if scratch_creative_base
                            else scratch_song_dna_hint
                        )
                    songwriter_plan = plan_song_blueprint(
                        creative_prompt=scratch_creative_base,
                        target_genre=genre,
                        bpm=(
                            scratch_target_bpm
                            if scratch_remix_active
                            else compiled_scaps.resolved_bpm
                        ),
                        key_musical=(
                            scratch_consensus_key_musical
                            if (scratch_remix_active and scratch_consensus_key_musical)
                            else compiled_scaps.resolved_key_musical
                        ),
                        duration_sec=synth_duration_sec,
                        explicit_lyrics="[Instrumental]" if scratch_remix_active else lyrics,
                        taste_profile=learned_profile,
                        cluster_blueprint=(
                            cluster_analysis.blueprint if cluster_analysis is not None else ""
                        ),
                        is_private_unreleased=private_unreleased,
                        is_remix=(not zero_input_create) and (not scratch_remix_active),
                        pre_clean_vocals=effective_pre_clean_vocals,
                        vocal_mode=(
                            "instrumental_dub"
                            if scratch_remix_active
                            else (vocal_mode or compiled_scaps.vocal_mode)
                        ),
                        melodic_density=melodic_density or compiled_scaps.melodic_density,
                        env=source_env,
                        gemini_client=cluster_gemini_client,
                    )
                    active_songwriter_caption = songwriter_plan.producer_caption
                    synth_artifacts["songwriter_source"] = songwriter_plan.source
                    synth_artifacts["vocal_mode"] = songwriter_plan.vocal_mode
                    synth_artifacts["melodic_density"] = songwriter_plan.melodic_density
                    synth_artifacts["songwriter_caption_chars"] = str(
                        len(songwriter_plan.producer_caption)
                    )
                    conditioning_dict: dict[str, Any] = {
                        **conditioning.to_dict(),
                        "text_prompt": songwriter_plan.producer_caption,
                        "scaps_prompt": compiled_scaps.scaps_prompt,
                        "dsp_conditioning_prompt": conditioning.text_prompt,
                        "creative_prompt": effective_creative_prompt,
                        "requested_engine": engine,
                        "target_genre": genre,
                        "remix_strength": resolved_remix_strength,
                        "lora_adapter_name": cleaned_lora_adapter,
                        "lora_scale": resolved_lora_scale,
                        "quality_mode": resolved_quality_mode,
                        "num_candidates": resolved_num_candidates,
                        "inference_steps": resolved_inference_steps,
                        "flash_loop_depth": (
                            3 if resolved_quality_mode in ("studio", "master") else 2
                        ),
                        "flash_max_wall_sec": (
                            320.0 if resolved_quality_mode == "master" else 270.0
                        ),
                        "bpm": (
                            scratch_target_bpm if scratch_remix_active else songwriter_plan.bpm
                        ),
                        "key_camelot": compiled_scaps.resolved_key_camelot,
                        "key_musical": songwriter_plan.keyscale,
                        "timesignature": songwriter_plan.timesignature,
                        "language": songwriter_plan.language,
                        "lyrics": (
                            "[Instrumental]"
                            if scratch_remix_active
                            else songwriter_plan.lyrics_with_tags
                        ),
                        "instrumental": (
                            True if scratch_remix_active else songwriter_plan.is_instrumental
                        ),
                        "negative_prompt": songwriter_plan.negative_prompt,
                        "flash_plan_yaml": songwriter_plan.to_flash_plan_yaml(),
                        "songwriter_source": songwriter_plan.source,
                        "guidance_method": compiled_scaps.guidance_method,
                        "create_from_scratch": bool(zero_input_create or scratch_remix_active),
                        "remix_from_scratch": bool(scratch_remix_active),
                        "allow_noncommercial_private_prep": bool(allow_noncommercial_private_prep),
                        "taste_profile": learned_profile.to_dict(),
                    }
                    if active_sculpt_plan is not None:
                        if active_sculpt_plan.resolved_complete_from_vocal:
                            conditioning_dict["complete_from_vocal"] = True
                            conditioning_dict["task_type"] = "complete"
                        if active_sculpt_plan.resolved_retake_variance is not None:
                            conditioning_dict["retake_variance"] = (
                                active_sculpt_plan.resolved_retake_variance
                            )
                    if active_crate_dict is not None:
                        conditioning_dict["crate_dna"] = active_crate_dict
                    if active_crate_dna is not None and active_crate_dna.clap2_centroid:
                        conditioning_dict["clap2_crate_centroid"] = list(
                            active_crate_dna.clap2_centroid
                        )
                    genre_learned_prior = learned_profile.for_genre(genre)
                    kept_clap2_c = (
                        list(genre_learned_prior.clap2_kept_centroid)
                        if (
                            genre_learned_prior is not None
                            and genre_learned_prior.clap2_kept_centroid
                        )
                        else list(learned_profile.global_clap2_kept_centroid)
                    )
                    killed_clap2_c = (
                        list(genre_learned_prior.clap2_killed_centroid)
                        if (
                            genre_learned_prior is not None
                            and genre_learned_prior.clap2_killed_centroid
                        )
                        else list(learned_profile.global_clap2_killed_centroid)
                    )
                    if kept_clap2_c:
                        conditioning_dict["clap2_kept_centroid"] = kept_clap2_c
                    if killed_clap2_c:
                        conditioning_dict["clap2_killed_centroid"] = killed_clap2_c
                    abc_remix_result: ABCRemixResult | None = None
                    raw_abc_input = abc_score.strip() or (
                        extract_abc_from_text(effective_creative_prompt) or ""
                    )
                    synth_request_payload = conditioning.request.model_dump(mode="json")
                    if engine == "ace_music_v1_flash":
                        conditioning_dict["abc_remix_options"] = {
                            "contour_strategy": abc_contour_strategy,
                            "core_similarity": float(abc_core_similarity),
                            "variation_strength": float(abc_variation_strength),
                            "rhythm_jitter": float(abc_rhythm_jitter),
                            "reharmonize_mode": abc_reharmonize_mode,
                            "ins_track_mode": abc_ins_track_mode,
                            "seed": int(abc_seed),
                        }
                        if raw_abc_input:
                            abc_remix_result = remix_abc_score(
                                raw_abc_input,
                                contour_strategy=abc_contour_strategy,
                                core_similarity=abc_core_similarity,
                                variation_strength=abc_variation_strength,
                                rhythm_jitter=abc_rhythm_jitter,
                                reharmonize_mode=abc_reharmonize_mode,
                                ins_track_mode=abc_ins_track_mode,
                                seed=abc_seed,
                            )
                            conditioning_dict["abc_score"] = abc_remix_result.to_wrapped_abc()
                            conditioning_dict["abc_score_raw"] = abc_remix_result.remixed_abc
                            conditioning_dict["recommended_max_duration"] = (
                                abc_remix_result.recommended_max_duration
                            )
                            conditioning_dict["abc_remix_telemetry"] = (
                                abc_remix_result.similarity_report.to_dict()
                            )
                            synth_request_payload["duration_sec"] = round(
                                min(
                                    max(1.0, float(abc_remix_result.recommended_max_duration)),
                                    360.0,
                                ),
                                2,
                            )
                    if cluster_analysis is not None:
                        conditioning_dict["bpm"] = cluster_analysis.cluster_dna["target_bpm"]
                        conditioning_dict["key_camelot"] = cluster_analysis.cluster_dna[
                            "target_key_camelot"
                        ]
                        if cluster_analysis.cluster_dna.get("target_key_musical"):
                            conditioning_dict["key_musical"] = cluster_analysis.cluster_dna[
                                "target_key_musical"
                            ]
                        conditioning_dict["swing_ratio_pct"] = cluster_analysis.cluster_dna[
                            "target_swing_ratio"
                        ]
                        conditioning_dict["cluster_blueprint"] = cluster_analysis.blueprint
                        if cluster_analysis.reference_wavs:
                            primary_ref_wav = cluster_analysis.reference_wavs[0]
                            if primary_ref_wav.is_file():
                                upload_ref_wav = primary_ref_wav
                                # MusicMorpher (arXiv:2612.35949) insight: beat-aligning reference
                                # audio before neural conditioning prevents timing shimmer.
                                ref_bpm = float(
                                    (
                                        cluster_analysis.references[0].get("bpm")
                                        if cluster_analysis.references
                                        else 0.0
                                    )
                                    or 0.0
                                )
                                align_target_bpm = (
                                    float(source_dsp_report.bpm)
                                    if not zero_input_create
                                    and float(source_dsp_report.bpm or 0.0) > 0.0
                                    else float(
                                        compiled_scaps.resolved_bpm
                                        or cluster_analysis.cluster_dna.get("target_bpm")
                                        or 0.0
                                    )
                                )
                                if (
                                    ref_bpm > 0.0
                                    and align_target_bpm > 0.0
                                    and abs(ref_bpm - align_target_bpm) > 0.5
                                    and 0.65 <= (align_target_bpm / ref_bpm) <= 1.50
                                ):
                                    aligned_ref_wav = ws.path(
                                        "stems", f"{stem_name}_aligned_ref_48k.wav"
                                    )
                                    with contextlib.suppress(Exception):
                                        grid_lock_stem(
                                            primary_ref_wav,
                                            aligned_ref_wav,
                                            source_bpm=ref_bpm,
                                            target_bpm=align_target_bpm,
                                            preserve_formants=True,
                                        )
                                        if aligned_ref_wav.is_file():
                                            upload_ref_wav = aligned_ref_wav
                                            synth_artifacts["reference_beat_aligned"] = (
                                                f"{ref_bpm:.1f}->{align_target_bpm:.1f}bpm"
                                            )
                                with contextlib.suppress(Exception):
                                    b2_ref_key = f"refs/{track_id}/primary_ref_48k.wav"
                                    resolved_b2.upload_file(
                                        upload_ref_wav,
                                        b2_ref_key,
                                        content_type="audio/wav",
                                    )
                                    b2_staged_bytes += int(upload_ref_wav.stat().st_size)
                                    conditioning_dict["b2_reference_audio_key"] = b2_ref_key
                    if (
                        not conditioning_dict.get("b2_reference_audio_key")
                        and resolved_drive is not None
                        and hasattr(resolved_drive, "list_reference_tracks")
                        and hasattr(resolved_drive, "download_track")
                        and (drive_client is None or readiness.drive_ready)
                    ):
                        # Wave 43 Root-Cause Breakthrough: Never feed torch.zeros (silence) into
                        # ACE-Step 1.5 reference_audio or skip Flash --style when Blayne already
                        # has real studio reference masters sitting in Google Drive /References!
                        with contextlib.suppress(Exception):
                            raw_ref_entries = resolved_drive.list_reference_tracks(
                                create_if_missing=False
                            )
                            genre_keywords: dict[str, tuple[str, ...]] = {
                                "tech_house": (
                                    "gorgon",
                                    "stussy",
                                    "pawsa",
                                    "beltran",
                                    "baker",
                                    "versatile",
                                    "tech",
                                    "minimal",
                                    "house",
                                ),
                                "uk_garage": (
                                    "virji",
                                    "conducta",
                                    "ipc",
                                    "oppidan",
                                    "mph",
                                    "salute",
                                    "diffrent",
                                    "pigeon",
                                    "whippet",
                                    "need it",
                                    "damager",
                                    "garage",
                                ),
                                "speed_garage": (
                                    "virji",
                                    "conducta",
                                    "ipc",
                                    "mph",
                                    "damager",
                                    "pigeon",
                                    "whippet",
                                    "speed",
                                    "garage",
                                ),
                                "bassline": (
                                    "virji",
                                    "mph",
                                    "oppidan",
                                    "pigeon",
                                    "damager",
                                    "bassline",
                                    "garage",
                                ),
                            }
                            kws = genre_keywords.get(genre, genre_keywords["uk_garage"])
                            ref_pool: list[tuple[int, int, str, str]] = []
                            for entry in raw_ref_entries:
                                if isinstance(entry, Mapping):
                                    fid = str(entry.get("id") or "").strip()
                                    rname = str(entry.get("name") or "").strip()
                                    rsz = int(entry.get("size") or 0)
                                else:
                                    fid = str(
                                        getattr(entry, "file_id", "") or getattr(entry, "id", "")
                                    ).strip()
                                    rname = str(getattr(entry, "name", "")).strip()
                                    rsz = int(getattr(entry, "size", 0) or 0)
                                if not fid or not rname or rsz > 80 * 1024 * 1024:
                                    continue
                                rlow = rname.lower()
                                if Path(rname).suffix.lower() not in (
                                    ".wav",
                                    ".flac",
                                    ".aiff",
                                    ".aif",
                                    ".mp3",
                                    ".m4a",
                                ):
                                    continue
                                is_rip = (
                                    1
                                    if any(
                                        tok in rlow
                                        for tok in ("[rip]", "rip ", "_rip", "soundcloud rip")
                                    )
                                    else 0
                                )
                                genre_miss = 0 if any(kw in rlow for kw in kws) else 1
                                ref_pool.append((genre_miss, is_rip, rname, fid))
                            if ref_pool:
                                ref_pool.sort(key=lambda x: (x[0], x[1], x[2].lower()))
                                best_tier = [
                                    r
                                    for r in ref_pool
                                    if r[0] == ref_pool[0][0] and r[1] == ref_pool[0][1]
                                ]
                                pick_idx = abs(hash(f"{track_id}:{genre}")) % len(best_tier)
                                _, _, chosen_name, chosen_fid = best_tier[pick_idx]
                                raw_ref_dl = ws.path(
                                    "stems", f"vault_ref_raw{Path(chosen_name).suffix or '.mp3'}"
                                )
                                dl_res = resolved_drive.download_track(
                                    chosen_fid,
                                    raw_ref_dl,
                                    rights_attestation_confirmed=rights_confirmed,
                                )
                                dl_path = (
                                    Path(dl_res[0]) if isinstance(dl_res, tuple) else Path(dl_res)
                                )
                                if dl_path.is_file() and dl_path.stat().st_size > 0:
                                    dec_ref, _, _ = _decode_to_48k_stereo_wav(
                                        dl_path, ws.path("stems", "vault_ref_dec_48k.wav")
                                    )
                                    # Slice peak-energy 30s drop window for reference timbre
                                    ref_arr, ref_sr = sf.read(
                                        str(dec_ref), dtype="float32", always_2d=True
                                    )
                                    win_n = min(ref_arr.shape[0], int(ref_sr * 30.0))
                                    if ref_arr.shape[0] > win_n + ref_sr:
                                        step_n = max(ref_sr, int(ref_sr * 4.0))
                                        best_s, best_e = 0, -1.0
                                        for s in range(0, ref_arr.shape[0] - win_n, step_n):
                                            e = float(np.mean(np.square(ref_arr[s : s + win_n])))
                                            if e > best_e:
                                                best_e = e
                                                best_s = s
                                        ref_arr = ref_arr[best_s : best_s + win_n]
                                    peak_ref_wav = ws.path("stems", "vault_ref_peak30_48k.wav")
                                    sf.write(
                                        str(peak_ref_wav),
                                        ref_arr,
                                        int(ref_sr),
                                        subtype="PCM_16",
                                        format="WAV",
                                    )
                                    upload_vault_ref = peak_ref_wav
                                    align_tgt_bpm = float(
                                        compiled_scaps.resolved_bpm
                                        or conditioning_dict.get("bpm")
                                        or (128.0 if genre == "tech_house" else 134.0)
                                    )
                                    with contextlib.suppress(Exception):
                                        ref_bpm_val = float(analyze_track(peak_ref_wav).bpm or 0.0)
                                        if (
                                            ref_bpm_val > 0.0
                                            and align_tgt_bpm > 0.0
                                            and abs(ref_bpm_val - align_tgt_bpm) > 0.5
                                            and 0.65 <= (align_tgt_bpm / ref_bpm_val) <= 1.50
                                        ):
                                            aligned_vault = ws.path(
                                                "stems", "vault_ref_aligned_48k.wav"
                                            )
                                            grid_lock_stem(
                                                peak_ref_wav,
                                                aligned_vault,
                                                source_bpm=ref_bpm_val,
                                                target_bpm=align_tgt_bpm,
                                                preserve_formants=True,
                                            )
                                            if aligned_vault.is_file():
                                                upload_vault_ref = aligned_vault
                                                synth_artifacts["reference_beat_aligned"] = (
                                                    f"{ref_bpm_val:.1f}->{align_tgt_bpm:.1f}bpm"
                                                )
                                    b2_vault_key = f"refs/{track_id}/auto_vault_ref_48k.wav"
                                    resolved_b2.upload_file(
                                        upload_vault_ref,
                                        b2_vault_key,
                                        content_type="audio/wav",
                                    )
                                    b2_staged_bytes += int(upload_vault_ref.stat().st_size)
                                    conditioning_dict["b2_reference_audio_key"] = b2_vault_key
                                    synth_artifacts["auto_reference_timbre_source"] = Path(
                                        chosen_name
                                    ).name[:80]
                    if parsed_retake_sec is not None:
                        conditioning_dict["retake_at_sec"] = parsed_retake_sec
                    if parsed_retake_end_sec is not None:
                        conditioning_dict["retake_end_sec"] = parsed_retake_end_sec
                    if (
                        cleaned_surgical_source_b2_key
                        and parsed_retake_sec is not None
                        and not active_b2_source_key
                    ):
                        active_b2_source_key = cleaned_surgical_source_b2_key
                        synth_artifacts["surgical_repair_source_b2_key"] = (
                            cleaned_surgical_source_b2_key
                        )
                    b2_synth_output_key = f"synth/{track_id}/{safe_b2_stem}_{genre}_synth.wav"
                    synth_b2_source_key = "" if scratch_remix_active else active_b2_source_key
                    # Wave 39: Calibrate default LoRA weight (0.50 scratch remix / 0.60 originals)
                    # when caller left the legacy 0.75 fallback so LoRA polishes cleanly without
                    # overpowering modern 4x4 Nu-UKG / Speed Garage prompts.
                    effective_lora_scale = resolved_lora_scale
                    if cleaned_lora_adapter and abs(float(resolved_lora_scale) - 0.75) < 1e-6:
                        effective_lora_scale = 0.50 if scratch_remix_active else 0.60
                    try:
                        if modal_synth_invoker is not None:
                            modal_result = _call_custom_modal_invoker(
                                modal_synth_invoker,
                                synthesis_request=synth_request_payload,
                                b2_source_key=synth_b2_source_key,
                                b2_output_key=b2_synth_output_key,
                                b2_config=b2_worker_cfg,
                                conditioning=conditioning_dict,
                                engine=engine,
                                retake_at_sec=parsed_retake_sec,
                                strict_neural=bool(strict_neural),
                                remix_strength=resolved_remix_strength,
                                lora_adapter_name=cleaned_lora_adapter,
                                lora_scale=effective_lora_scale,
                            )
                        else:
                            modal_result = _invoke_modal_synthesize_remix(
                                synthesis_request=synth_request_payload,
                                b2_source_key=synth_b2_source_key,
                                b2_output_key=b2_synth_output_key,
                                b2_config=b2_worker_cfg,
                                conditioning=conditioning_dict,
                                engine=engine,
                                retake_at_sec=parsed_retake_sec,
                                strict_neural=bool(strict_neural),
                                remix_strength=resolved_remix_strength,
                                lora_adapter_name=cleaned_lora_adapter,
                                lora_scale=effective_lora_scale,
                                env=source_env,
                                timeout_sec=resolved_modal_timeout_sec,
                            )

                        returned_b2_key = str(
                            modal_result.get("b2_output_key") or b2_synth_output_key
                        )
                        downloaded_synth_raw = ws.path(
                            "synth", f"{stem_name}_{genre}_synth_raw.wav"
                        )
                        resolved_b2.download_file(returned_b2_key, downloaded_synth_raw)
                        if downloaded_synth_raw.is_file():
                            synth_bytes = int(downloaded_synth_raw.stat().st_size)
                            b2_staged_bytes += synth_bytes
                            b2_egress_bytes += synth_bytes
                        synth_wav_48k, _, _ = _decode_to_48k_stereo_wav(
                            downloaded_synth_raw,
                            ws.path("synth", f"{stem_name}_{genre}_synth_48k.wav"),
                        )
                        master_input_wav = synth_wav_48k

                        resolved_tier = str(
                            modal_result.get("compute_tier") or decision.compute_tier
                        )
                        if resolved_tier in ("modal_l4", "modal_a10g", "modal_a100"):
                            ticket = ticket.model_copy(update={"compute_tier": resolved_tier})
                        engine_used = str(modal_result.get("engine_used") or engine)
                        neural_synth_gpu = str(modal_result.get("gpu_type", target_gpu))
                        neural_synth_mode = str(
                            modal_result.get("model_mode", "ace_step_15_xl_turbo_gpu")
                        )
                        if modal_result.get("elapsed_sec") is not None:
                            neural_synth_elapsed_sec = float(modal_result["elapsed_sec"])
                        raw_rank = modal_result.get("candidate_ranking")
                        if isinstance(raw_rank, Mapping):
                            candidate_ranking_for_summary = dict(raw_rank)
                        modal_is_fallback = bool(
                            modal_result.get(
                                "is_fallback",
                                "fallback" in neural_synth_mode.lower(),
                            )
                        )
                        modal_fb_reason = (
                            str(modal_result.get("fallback_reason") or "").strip() or None
                        )
                        modal_checkpoint = str(modal_result.get("checkpoint") or "")
                        if strict_neural and modal_is_fallback:
                            raise StrictNeuralExecutionError(
                                f"Strict Neural Mode rejected DSP fallback render for "
                                f"engine='{engine_used}' ({modal_fb_reason or neural_synth_mode}). "
                                "Run 'Warmup Modal Model Weights' workflow."
                            )
                        neural_synth_status = "fallback" if modal_is_fallback else "completed"
                        neural_synth_note = f"completed ({resolved_tier})"
                        neural_execution_for_summary = build_neural_execution_telemetry(
                            mode="fallback" if modal_is_fallback else "neural",
                            is_fallback=modal_is_fallback,
                            checkpoint=modal_checkpoint,
                            fallback_reason=modal_fb_reason,
                            remix_strength=resolved_remix_strength,
                            lora_adapter_name=cleaned_lora_adapter or None,
                        )
                        synth_artifacts.update(
                            {
                                "engine_used": engine_used,
                                "synth_b2_key": returned_b2_key,
                                "synth_engine_used": engine_used,
                                "synth_gpu_type": neural_synth_gpu,
                                "synth_model_mode": neural_synth_mode,
                                "quality_mode": resolved_quality_mode,
                            }
                        )
                        if (zero_input_create or scratch_remix_active) and not modal_is_fallback:
                            snap_goal = (
                                scratch_target_bpm
                                if scratch_remix_active
                                else compiled_scaps.resolved_bpm
                            )
                            snapped_wav, snap_from, snap_to = _maybe_micro_snap_club_bpm(
                                master_input_wav,
                                output_path=ws.path("synth", f"{stem_name}_{genre}_bpm_locked.wav"),
                                target_bpm=snap_goal,
                            )
                            if snap_from is not None and snap_to is not None:
                                master_input_wav = snapped_wav
                                synth_artifacts["bpm_grid_snapped_from"] = f"{snap_from:.2f}"
                                synth_artifacts["bpm_grid_snapped_to"] = f"{snap_to:.2f}"
                        if (
                            scratch_remix_active
                            and scratch_isolated_acapella_wav is not None
                            and scratch_isolated_acapella_wav.is_file()
                            and master_input_wav.is_file()
                            and not modal_is_fallback
                        ):
                            marry_wav = ws.path(
                                "synth", f"{stem_name}_{genre}_from_scratch_remix.wav"
                            )
                            marry_res = marry_acapella_to_scratch_instrumental(
                                acapella_path=scratch_isolated_acapella_wav,
                                instrumental_path=master_input_wav,
                                output_path=marry_wav,
                                source_bpm=float(source_dsp_report.bpm or 130.0),
                                target_bpm=float(scratch_target_bpm),
                                vocal_mode=remix_vocal_mode,
                                vocal_gain_db=float(remix_vocal_gain_db),
                                vocal_drop_stop=bool(remix_vocal_drop_stop),
                                source_downbeat_offset_sec=scratch_downbeat_offset_sec,
                                save_split_stems=True,
                                reference_harmonic_path=wav_path if wav_path.is_file() else None,
                                auto_harmonic_key_lock=True,
                            )
                            if marry_res.output_path.is_file():
                                master_input_wav = marry_res.output_path
                                scratch_aligned_vocal_wav = marry_res.aligned_vocal_path
                                scratch_carved_inst_wav = marry_res.carved_instrumental_path
                                synth_artifacts["remix_from_scratch"] = "true"
                                synth_artifacts["remix_from_scratch_fold_mode"] = (
                                    marry_res.tempo_fold.fold_mode
                                )
                                synth_artifacts["remix_from_scratch_stretch_ratio"] = (
                                    f"{marry_res.tempo_fold.stretch_ratio:.4f}"
                                )
                                synth_artifacts["remix_from_scratch_vocal_mode"] = (
                                    marry_res.vocal_mode
                                )
                                synth_artifacts["remix_from_scratch_pocket_carve_db"] = (
                                    f"{marry_res.vocal_pocket_carve_db:.2f}"
                                )
                                synth_artifacts["remix_from_scratch_drop_stops"] = str(
                                    marry_res.vocal_drop_stops_applied
                                )
                                synth_artifacts["remix_from_scratch_downbeat_locked"] = (
                                    "true" if marry_res.downbeat_pocket_locked else "false"
                                )
                                synth_artifacts["remix_from_scratch_pitch_shift_semitones"] = str(
                                    marry_res.instrumental_pitch_shift_semitones
                                )
                                synth_artifacts["remix_from_scratch_harmonic_alignment"] = (
                                    f"{marry_res.harmonic_alignment_score:.4f}"
                                )
                                synth_artifacts["remix_from_scratch_outro_breath_locked"] = (
                                    "true" if marry_res.vocal_outro_breath_locked else "false"
                                )
                                synth_artifacts["remix_from_scratch_outro_dub_tail"] = (
                                    "true" if marry_res.vocal_outro_dub_tail_applied else "false"
                                )
                        if parsed_retake_sec is not None:
                            synth_artifacts["retake_at_sec"] = f"{parsed_retake_sec:g}"
                        if parsed_retake_end_sec is not None:
                            synth_artifacts["retake_end_sec"] = f"{parsed_retake_end_sec:g}"
                        if abc_remix_result is not None:
                            synth_artifacts["abc_remix_strategy"] = abc_remix_result.strategy
                            synth_artifacts["abc_recommended_max_duration"] = (
                                f"{abc_remix_result.recommended_max_duration:g}"
                            )
                    except Exception as modal_exc:
                        sanitized_modal_err = sanitize_error_message(modal_exc, source_env)
                        failure_label = (
                            "Modal timed out"
                            if isinstance(modal_exc, TimeoutError)
                            else "Modal unreachable"
                        )
                        neural_synth_status = "fallback"
                        neural_synth_note = (
                            f"fallback ({failure_label}: {sanitized_modal_err}; continued with "
                            "live DSP mastering and Serato DJ tagging)"
                        )
                        neural_execution_for_summary = build_neural_execution_telemetry(
                            mode="fallback",
                            is_fallback=True,
                            checkpoint="",
                            fallback_reason=sanitized_modal_err,
                            remix_strength=resolved_remix_strength,
                            lora_adapter_name=cleaned_lora_adapter or None,
                        )
                        if strict_neural:
                            if not isinstance(modal_exc, StrictNeuralExecutionError) and (
                                "StrictNeuralExecutionError:" in str(modal_exc)
                            ):
                                raise StrictNeuralExecutionError(sanitized_modal_err) from modal_exc
                            raise

            # 8. Optional StemFX Transfer -> Matchering 2.0 -> Club Mid/Side Mastering
            if zero_input_create and not master_input_wav.is_file():
                sym_fallback = render_symbolic_club_arrangement(
                    ws.root / "symbolic_fallback",
                    genre=genre,
                    creative_prompt=effective_creative_prompt,
                    target_bpm=source_dsp_report.bpm,
                    target_key_camelot=source_dsp_report.key_camelot,
                    target_swing_ratio=source_dsp_report.swing_ratio_pct,
                    export_stems_and_midi=True,
                    duration_sec=min(duration_sec, 32.0),
                )
                master_input_wav = sym_fallback.mix_wav_path
                if symbolic_midi_path is None:
                    symbolic_midi_path = sym_fallback.midi_path
                synth_artifacts["zero_input_fallback_mode"] = "symbolic_music_skill_cpu"

            ticket = resolved_store.upsert_job_ticket(
                ticket.model_copy(update={"status": "mastering"})
            )
            phase_timer.mark("modal_synth", detail=f"engine={engine_used}")

            # 8a. Meta Stem Fission 4-stem separation FIRST so StemFX, Club Humanizer, and
            #     16+16 DJ Extended Mix all operate on real drums/bass/vocals/other stems!
            effective_club_humanizer = (
                bool(club_humanizer)
                if club_humanizer is not None
                else (engine in _CLUB_HUMANIZER_DEFAULT_ENGINES)
            )
            will_run_matchering = bool(
                cluster_analysis is not None
                and cluster_matchering_enabled
                and cluster_analysis.reference_wavs
            )
            active_crate_target_band_db: Mapping[str, float] | None = (
                active_crate_dna.target_band_db
                if (active_crate_dna is not None and active_crate_dna.target_band_db)
                else None
            )
            crate_eq_blend_val = 0.35 if will_run_matchering else 0.55
            crate_eq_applied_flag = False
            use_4stem_for_main_master = bool(
                club_humanize_stems
                or enable_v3_daw_resynth
                or scratch_remix_active
                or (active_sculpt_plan is not None and active_sculpt_plan.has_nonzero_stem_gains())
            )
            finisher_stems: dict[str, Path] = {}
            four_stem_roles = ("drums", "bass", "vocals", "other")
            if all(
                k in stem_drive_upload_files and stem_drive_upload_files[k].is_file()
                for k in four_stem_roles
            ):
                finisher_stems = {k: stem_drive_upload_files[k] for k in four_stem_roles}
            elif (
                (use_4stem_for_main_master or dj_extended_mix)
                and master_input_wav.is_file()
                and (modal_roformer_invoker is not None or readiness.modal_ready)
                and modal_monthly_spend_usd < modal_policy.soft_cap_usd
            ):
                try:
                    # Wave 27: On From-Scratch Remixes, separate ONLY the pure carved instrumental
                    # and plug the untouched locked acapella straight into finisher_stems["vocals"]
                    # (zero double-separation vocal degradation + 100% pure ghost-free Club Dub!).
                    use_pristine_scratch_split = (
                        scratch_remix_active
                        and scratch_carved_inst_wav is not None
                        and scratch_carved_inst_wav.is_file()
                        and scratch_aligned_vocal_wav is not None
                        and scratch_aligned_vocal_wav.is_file()
                    )
                    finisher_upload_wav = (
                        scratch_carved_inst_wav
                        if (use_pristine_scratch_split and scratch_carved_inst_wav is not None)
                        else master_input_wav
                    )
                    finisher_src_key = f"stems/{track_id}/finisher_src.wav"
                    resolved_b2.upload_file(
                        finisher_upload_wav,
                        finisher_src_key,
                        content_type="audio/wav",
                    )
                    b2_staged_bytes += int(finisher_upload_wav.stat().st_size)
                    fin_last_exc: Exception | None = None
                    # Wave 43: Only run `stem_fission_large` when re-summing the main master;
                    # DJ intro/outro + Dub export uses fast mode (~25s).
                    fin_modes = (
                        ("stem_fission_large", "stem_fission_fast", "subroformer_4stem_48k")
                        if (
                            use_4stem_for_main_master
                            and resolved_quality_mode in ("studio", "master")
                        )
                        else ("stem_fission_fast", "subroformer_4stem_48k")
                    )
                    for fin_mode in fin_modes:
                        try:
                            fin_res = _run_roformer_pass(
                                source_key=finisher_src_key,
                                output_prefix=f"stems/{track_id}/finisher_stems",
                                mode=fin_mode,
                            )
                            fin_keys = fin_res.get("stems_b2_keys") or fin_res.get("stem_b2_keys")
                            candidate_stems: dict[str, Path] = {}
                            roles_to_fetch = (
                                ("drums", "bass", "other")
                                if use_pristine_scratch_split
                                else four_stem_roles
                            )
                            if isinstance(fin_keys, Mapping):
                                for role in roles_to_fetch:
                                    b2_k = str(fin_keys.get(role) or "")
                                    if b2_k:
                                        local_s = ws.path(
                                            "stems", f"{stem_name}_finisher_{role}.wav"
                                        )
                                        resolved_b2.download_file(b2_k, local_s)
                                        if local_s.is_file():
                                            sz = int(local_s.stat().st_size)
                                            b2_staged_bytes += sz
                                            b2_egress_bytes += sz
                                            candidate_stems[role] = local_s
                            if candidate_stems:
                                if (
                                    use_pristine_scratch_split
                                    and scratch_aligned_vocal_wav is not None
                                ):
                                    candidate_stems["vocals"] = scratch_aligned_vocal_wav
                                    synth_artifacts["scratch_pristine_vocal_routing"] = "true"
                                finisher_stems = candidate_stems
                                synth_artifacts["club_humanize_stems_source"] = str(
                                    fin_res.get("model_mode", fin_mode)
                                )
                                if fin_last_exc is not None:
                                    synth_artifacts["club_humanize_stems_fallback_reason"] = (
                                        sanitize_error_message(fin_last_exc, source_env)[:180]
                                    )
                                break
                        except Exception as mode_exc:
                            fin_last_exc = mode_exc
                    if not finisher_stems and fin_last_exc is not None:
                        raise fin_last_exc
                except Exception as exc:
                    synth_artifacts["club_humanize_stems_error"] = sanitize_error_message(
                        exc, source_env
                    )[:240]
                phase_timer.mark(
                    "stem_fission_4stem",
                    detail=synth_artifacts.get("club_humanize_stems_source", "none"),
                )

            # 8a-2. Optional default-OFF BOOLY AUDIO v3 Headless REAPER / Hybrid Drum+Sub Resynth
            if enable_v3_daw_resynth and finisher_stems:
                try:
                    v3_bpm = float(
                        scratch_target_bpm
                        if scratch_remix_active
                        else (compiled_scaps.resolved_bpm or source_dsp_report.bpm or 134.0)
                    )
                    v3_out_dir = ws.path("output", f"{stem_name}_{genre}_v3_daw")
                    v3_res = maybe_run_v3_daw_resynth(
                        finisher_stems,
                        v3_out_dir,
                        bpm=v3_bpm,
                        enable_v3_daw_resynth=True,
                    )
                    if v3_res is not None and v3_res.master_wav_path.is_file():
                        master_input_wav = v3_res.master_wav_path
                        synth_artifacts["v3_daw_resynth_applied"] = "true"
                        synth_artifacts["v3_daw_resynth_backend"] = str(
                            v3_res.render_result.backend
                        )
                        synth_artifacts["v3_daw_resynth_peak_dbtp"] = (
                            f"{v3_res.render_result.true_peak_dbtp:.2f}"
                        )
                        synth_artifacts["v3_daw_resynth_rpp"] = str(v3_res.rpp_path.name)
                except Exception as exc:
                    synth_artifacts["v3_daw_resynth_error"] = sanitize_error_message(
                        exc, source_env
                    )[:240]
                phase_timer.mark("v3_daw_resynth")

            # 8b. Real 4-Stem StemFX Transfer (falls back to drums bus when 4 stems absent)
            if (
                effective_stemfx_transfer
                and cluster_analysis is not None
                and cluster_analysis.reference_wavs
            ):
                with contextlib.suppress(Exception):
                    stemfx_out = ws.path("output", f"{stem_name}_{genre}_stemfx.wav")
                    has_four_finisher = all(
                        k in finisher_stems and finisher_stems[k].is_file() for k in four_stem_roles
                    )
                    if has_four_finisher:
                        stem_bundle: dict[str, Path] = {
                            k: finisher_stems[k] for k in four_stem_roles
                        }
                        stemfx_stems_dir: Path | None = ws.path(
                            "stems", f"{stem_name}_stemfx_stems"
                        )
                    else:
                        # Full stereo mix: route through club-safe drums bus (32 Hz HPF)
                        # to preserve sub-bass and avoid double-layering vocals.
                        stem_bundle = {"drums": master_input_wav}
                        stemfx_stems_dir = None
                    sfx_res = apply_stemfx_transfer(
                        stem_bundle,
                        cluster_analysis.reference_wavs,
                        cluster_analysis.normalized_weights,
                        stemfx_out,
                        target_genre=genre,
                        output_stems_dir=stemfx_stems_dir,
                    )
                    stemfx_telemetry_for_summary = sfx_res.to_dict()
                    if sfx_res.applied and sfx_res.output_mix_path.is_file():
                        master_input_wav = sfx_res.output_mix_path
                        synth_artifacts["stemfx_transfer_mode"] = sfx_res.mode
                        if has_four_finisher and sfx_res.output_stem_paths:
                            updated_stems: dict[str, Path] = {}
                            for role in four_stem_roles:
                                p_raw = sfx_res.output_stem_paths.get(role)
                                p_obj = Path(p_raw) if p_raw else None
                                if p_obj is not None and p_obj.is_file():
                                    updated_stems[role] = p_obj
                            if len(updated_stems) == len(four_stem_roles):
                                finisher_stems = updated_stems
                                synth_artifacts["stemfx_4stem_active"] = "true"

            # 8c. Post-Synthesis De-AI Club Humanizer + Long-Horizon Drift Compensation + Crate EQ
            if effective_club_humanizer and master_input_wav.is_file():
                try:
                    # Auto vocal-stem-only LavaSR v2 clarity rescue if vocals are muffled or toggled
                    if (
                        "vocals" in finisher_stems
                        and finisher_stems["vocals"].is_file()
                        and not synth_artifacts.get("lavasr_vocal_restore")
                    ):
                        with contextlib.suppress(Exception):
                            rescued_voc, lava_mode, lava_auto = (
                                _maybe_auto_rescue_muffled_vocal_stem(
                                    finisher_stems["vocals"],
                                    ws.path("stems", f"{stem_name}_finisher_vocals_lavasr_48k.wav"),
                                    explicit_enabled=bool(lavasr_vocal_restore),
                                )
                            )
                            if lava_mode is not None and rescued_voc.is_file():
                                finisher_stems["vocals"] = rescued_voc
                                synth_artifacts["lavasr_vocal_restore"] = lava_mode
                                synth_artifacts["lavasr_auto_triggered"] = (
                                    "true" if lava_auto else "false"
                                )
                    humanized_wav = ws.path("output", f"{stem_name}_{genre}_humanized.wav")
                    hum_bpm = float(
                        scratch_target_bpm
                        if scratch_remix_active
                        else (compiled_scaps.resolved_bpm or source_dsp_report.bpm or 132.0)
                    )
                    if (
                        use_4stem_for_main_master
                        and len(finisher_stems) >= 2
                        and "drums" in finisher_stems
                    ):
                        hum_res = humanize_club_stems_mixdown(
                            finisher_stems,
                            humanized_wav,
                            target_genre=genre,
                            target_band_db=active_crate_target_band_db,
                            crate_eq_blend=crate_eq_blend_val,
                            bpm=hum_bpm,
                            stem_gain_overrides_db=(
                                active_sculpt_plan.stem_gains_db
                                if active_sculpt_plan is not None
                                else None
                            ),
                            extra_bass_punch=bool(
                                active_sculpt_plan is not None
                                and active_sculpt_plan.extra_bass_punch
                            ),
                            extra_dub_space=bool(
                                active_sculpt_plan is not None
                                and active_sculpt_plan.extra_dub_space
                            ),
                            skip_vocal_pre_polish=bool(
                                synth_artifacts.get("scratch_pristine_vocal_routing") == "true"
                            ),
                        )
                    else:
                        hum_res = humanize_club_mix_2bus(
                            master_input_wav,
                            humanized_wav,
                            target_genre=genre,
                            target_band_db=active_crate_target_band_db,
                            crate_eq_blend=crate_eq_blend_val,
                        )
                    if hum_res.output_path.is_file():
                        master_input_wav = hum_res.output_path
                        crate_eq_applied_flag = bool(hum_res.crate_eq_applied)
                        synth_artifacts["club_humanizer_mode"] = hum_res.mode
                        synth_artifacts["club_humanizer_shimmer_delta"] = (
                            f"{hum_res.shimmer_index_before:.3f}->{hum_res.shimmer_index_after:.3f}"
                        )
                        synth_artifacts["club_humanizer_mud_delta"] = (
                            f"{hum_res.mud_ratio_before:.3f}->{hum_res.mud_ratio_after:.3f}"
                        )
                        synth_artifacts["club_humanizer_sidechain_db"] = (
                            f"{hum_res.sidechain_duck_db:.2f}"
                        )
                        synth_artifacts["club_humanizer_vocal_demask_db"] = (
                            f"{hum_res.vocal_demask_db:.2f}"
                        )
                        synth_artifacts["club_humanizer_crate_eq_applied"] = (
                            "true" if hum_res.crate_eq_applied else "false"
                        )
                        synth_artifacts["club_humanizer_stem_drums_db"] = (
                            f"{hum_res.stem_rebalance_drums_db:+.2f}"
                        )
                        synth_artifacts["club_humanizer_stem_other_db"] = (
                            f"{hum_res.stem_rebalance_other_db:+.2f}"
                        )
                        synth_artifacts["club_humanizer_dub_space"] = (
                            "true" if hum_res.dub_space_applied else "false"
                        )
                        synth_artifacts["club_humanizer_hf_drift_db"] = (
                            f"{hum_res.long_horizon_hf_drift_db:.2f}"
                        )
                        synth_artifacts["club_humanizer_width_drift_pct"] = (
                            f"{hum_res.long_horizon_width_drift_pct:.2f}"
                        )
                        synth_artifacts["club_humanizer_drift_compensated"] = (
                            "true" if hum_res.long_horizon_compensated else "false"
                        )
                        synth_artifacts["club_humanizer_bass_projected"] = (
                            "true" if hum_res.bass_harmonic_projected else "false"
                        )
                        synth_artifacts["club_humanizer_bus_glue_gr_db"] = (
                            f"{hum_res.console_bus_glue_gr_db:.2f}"
                        )
                except Exception as exc:
                    synth_artifacts["club_humanizer_error"] = sanitize_error_message(
                        exc, source_env
                    )[:240]
                phase_timer.mark("club_humanizer")

            # 8d. Beat-Locked DJ Finishing (Wave 27: natural_record default on ALL neural runs;
            # eliminates robotic 26s copy-pasted 16-bar intro/outro loops heard in Wave 24A)
            extended_hotcues: list[Any] | None = None
            resolved_dj_arr_mode = "natural_record"
            if dj_extended_mix and master_input_wav.is_file():
                try:
                    ext_wav = ws.path("output", f"{stem_name}_{genre}_dj_extended.wav")
                    ext_bpm = float(
                        scratch_target_bpm
                        if scratch_remix_active
                        else (compiled_scaps.resolved_bpm or source_dsp_report.bpm or 132.0)
                    )
                    ext_res = build_dj_extended_club_mix(
                        master_input_wav,
                        ext_wav,
                        bpm=ext_bpm,
                        stem_paths=finisher_stems or None,
                        arrangement_mode=resolved_dj_arr_mode,
                    )
                    if ext_res.output_path.is_file():
                        master_input_wav = ext_res.output_path
                        extended_hotcues = list(ext_res.hotcues)
                        synth_artifacts["dj_extended_mix_arrangement_mode"] = resolved_dj_arr_mode
                        synth_artifacts["dj_extended_mix_bars"] = (
                            f"{ext_res.intro_bars}+{ext_res.outro_bars}"
                        )
                        synth_artifacts["dj_extended_mix_used_stems"] = (
                            "true" if ext_res.used_stems else "false"
                        )
                        synth_artifacts["dj_extended_mix_duration_sec"] = (
                            f"{ext_res.total_duration_sec:.2f}"
                        )
                        synth_artifacts["dj_extended_phrase_sweeps"] = (
                            "true" if ext_res.phrase_sweeps_applied else "false"
                        )
                        synth_artifacts["dj_extended_pre_drop_fakeout"] = (
                            "true" if ext_res.pre_drop_fakeout_applied else "false"
                        )
                        synth_artifacts["dj_extended_edge_silence_trimmed_sec"] = (
                            f"{ext_res.edge_silence_trimmed_sec:.2f}"
                        )
                        synth_artifacts["dj_extended_progressive_arrangement"] = (
                            "true" if ext_res.progressive_arrangement_applied else "false"
                        )
                except Exception as exc:
                    synth_artifacts["dj_extended_mix_error"] = sanitize_error_message(
                        exc, source_env
                    )[:240]
                phase_timer.mark("dj_extended_mix")

            # 8d-2. Optional Wave 44 Beat-Locked Studio 909/UKG Drum Core Anchor (Clean 2-Bus)
            if studio_drum_anchor and master_input_wav.is_file():
                with contextlib.suppress(Exception):
                    from packages.club_midside_master.studio_drum_anchor import (
                        StudioDrumAnchorConfig,
                        anchor_club_drums_2bus,
                    )

                    anchored_wav = ws.path("output", f"{stem_name}_{genre}_drum_anchored.wav")
                    anc_bpm = float(
                        scratch_target_bpm
                        if scratch_remix_active
                        else (compiled_scaps.resolved_bpm or source_dsp_report.bpm or 132.0)
                    )
                    anc_cfg = StudioDrumAnchorConfig(
                        kick_blend=0.28,
                        clap_blend=0.14,
                        hat_blend=0.10,
                        swing_pct=55.5 if genre == "tech_house" else 57.5,
                    )
                    anc_res = anchor_club_drums_2bus(
                        master_input_wav,
                        anchored_wav,
                        bpm=anc_bpm,
                        target_genre=genre,
                        config=anc_cfg,
                    )
                    if anc_res.applied and anc_res.output_path.is_file():
                        master_input_wav = anc_res.output_path
                        synth_artifacts["studio_drum_anchor_beats"] = (
                            f"{anc_res.beats_anchored}/{anc_res.beats_total}"
                        )
                        synth_artifacts["studio_drum_anchor_phase_ms"] = (
                            f"{anc_res.phase_offset_ms:.2f}"
                        )
                        phase_timer.mark("studio_drum_anchor")

            # 8e. Gentle Matchering 2.0 Tonal Glue (38% wet blend + skips quiet rips < -13 LUFS)
            matchering_applied = False
            matchering_note: str | None = None
            if will_run_matchering and cluster_analysis is not None:
                matchered_wav = ws.path("output", f"{stem_name}_{genre}_matchered.wav")
                mg_result = apply_cluster_matchering(
                    master_input_wav,
                    cluster_analysis.reference_wavs,
                    cluster_analysis.normalized_weights,
                    matchered_wav,
                    dry_wet_blend=0.38,
                    min_ref_lufs=-13.0,
                )
                matchering_applied = mg_result.applied
                matchering_note = mg_result.note
                if mg_result.applied and mg_result.output_path.is_file():
                    master_input_wav = mg_result.output_path
                    synth_artifacts["matchering_blend"] = "0.38"

            aiff_remote_name = f"{stem_name}_{genre}_master.aiff"
            raw_master_aiff = ws.path("output", f"{stem_name}_{genre}_raw_master.aiff")
            master_target_lufs = (
                _DSP_MASTER_ONLY_TARGET_LUFS
                if engine == "dsp_master_only"
                else selected_recipe.target_lufs
            )
            master_result = master_for_club(
                master_input_wav,
                raw_master_aiff,
                target_lufs=master_target_lufs,
                ceiling_dbtp=_DSP_MASTER_ONLY_CEILING_DBTP,
            )
            dsp_report_for_summary = master_result.dsp_report
            phase_timer.mark("club_master")

            with contextlib.suppress(Exception):
                master_spec = compute_spectral_band_profile(master_result.output_path)
                master_eq_db = compute_perceptual_eq_profile(master_result.output_path)
                master_sig = extract_dsp_signature(
                    master_result.dsp_report,
                    spectral_profile=master_spec,
                )
                master_affinity = score_candidate_taste_affinity(
                    master_sig,
                    learned_profile,
                    genre,
                    crate_dna=active_crate_dna,
                    candidate_band_db=master_eq_db,
                )
                taste_brain_for_summary = {
                    "confidence_stage": learned_profile.confidence_stage,
                    "auto_apply_taste": bool(auto_apply_taste),
                    "taste_affinity_score": master_affinity,
                    "crate_dna_calibrated": active_crate_dna is not None,
                    "crate_dna_track_count": (
                        int(active_crate_dna.track_count) if active_crate_dna is not None else 0
                    ),
                    "crate_eq_applied": crate_eq_applied_flag,
                    "overrides_applied": dict(compiled_scaps.taste_overrides_applied),
                    "resolved_bpm": compiled_scaps.resolved_bpm,
                    "resolved_key_musical": compiled_scaps.resolved_key_musical,
                    "dsp_signature": master_sig,
                    "master_eq_db": master_eq_db,
                }

            if cluster_analysis is not None:
                cluster_score = score_cluster_match(
                    cluster_analysis.cluster_dna,
                    master_result.dsp_report,
                    output_audio_path=master_result.output_path,
                )
                sound_cluster_for_summary = cluster_analysis.to_telemetry_dict(
                    matchering_applied=matchering_applied,
                    matchering_note=matchering_note,
                    cluster_match_score=cluster_score,
                )

            # Evaluate mastered deliverable with 3-Gate Critic (live Gemini Gate 3 ONLY if public;
            # fail-soft on Gemini API/quota/network errors so Drive /Output upload proceeds)
            active_gemini_critic: GeminiAudioCritic | None = None
            if not private_unreleased:
                try:
                    if gemini_critic is not None:
                        active_gemini_critic = gemini_critic
                    elif readiness.gemini_ready:
                        active_gemini_critic = GoogleGenAIAudioCritic(
                            api_key=resolve_gemini_api_key(source_env),
                            model=resolve_gemini_audio_critic_model(source_env),
                        )
                except Exception as gemini_init_exc:
                    gemini_critic_fallback_note = sanitize_error_message(
                        gemini_init_exc, source_env
                    )
                    active_gemini_critic = None

            use_modal_clap2 = modal_clap2_invoker is not None or (
                readiness.modal_ready
                and engine not in ("dsp_master_only", "symbolic_music_skill")
                and modal_synth_invoker is None
                and modal_roformer_invoker is None
                and modal_inpaint_invoker is None
                and modal_monthly_spend_usd < modal_policy.soft_cap_usd
            )
            active_clap2_scorer: Any = (
                ModalCLAP2Scorer(
                    b2_client=resolved_b2,
                    b2_worker_cfg=b2_worker_cfg,
                    track_id=str(track_id),
                    b2_anchor_key=active_b2_source_key,
                    invoker=modal_clap2_invoker,
                    env=source_env,
                    timeout_sec=resolved_modal_timeout_sec,
                )
                if use_modal_clap2
                else SpectralAnchorCLAP2Scorer()
            )
            critic = CalibratedThreeGateCritic(
                clap2_scorer=active_clap2_scorer,
                gemini_critic=active_gemini_critic,
            )
            critic_prompt = build_clap2_music_prompt(
                genre,
                songwriter_caption=active_songwriter_caption,
                creative_prompt=effective_creative_prompt,
                bpm=source_dsp_report.bpm,
            )
            critic_anchor_path = wav_path if wav_path.is_file() else None
            try:
                verdict = critic.evaluate(
                    master_result.output_path,
                    master_result.dsp_report,
                    manifest,
                    target_bpm=source_dsp_report.bpm,
                    text_prompt=critic_prompt,
                    anchor_audio_path=critic_anchor_path,
                )
            except Exception as gemini_exc:
                if active_gemini_critic is None:
                    raise
                gemini_critic_fallback_note = sanitize_error_message(gemini_exc, source_env)
                fallback_critic = CalibratedThreeGateCritic(
                    clap2_scorer=active_clap2_scorer,
                    gemini_critic=None,
                )
                fallback_verdict = fallback_critic.evaluate(
                    master_result.output_path,
                    master_result.dsp_report,
                    manifest,
                    target_bpm=source_dsp_report.bpm,
                    text_prompt=critic_prompt,
                    anchor_audio_path=critic_anchor_path,
                )
                verdict = fallback_verdict.model_copy(
                    update={
                        "actionable_feedback": (
                            f"{fallback_verdict.actionable_feedback} | "
                            f"Gemini Gate 3 fallback: {gemini_critic_fallback_note}"
                        )
                    }
                )
            clap2_scorer_mode: str | None = (
                active_clap2_scorer.last_mode
                if isinstance(active_clap2_scorer, ModalCLAP2Scorer)
                else "spectral_anchor_cpu"
            )
            clap2_tunejury_score: float | None = (
                active_clap2_scorer.last_tunejury_score
                if isinstance(active_clap2_scorer, ModalCLAP2Scorer)
                else None
            )
            clap2_fallback_reason: str | None = (
                active_clap2_scorer.last_fallback_reason
                if isinstance(active_clap2_scorer, ModalCLAP2Scorer)
                else None
            )
            if clap2_scorer_mode:
                synth_artifacts["clap2_scorer_mode"] = clap2_scorer_mode
            if clap2_tunejury_score is not None:
                synth_artifacts["clap2_tunejury_score"] = f"{clap2_tunejury_score:.2f}"
            if clap2_fallback_reason:
                synth_artifacts["clap2_fallback_reason"] = clap2_fallback_reason[:180]
            verdict_for_summary = verdict
            resolved_store.log_critic_reward(
                ticket.job_id,
                verdict,
                recipe_id=selected_recipe.recipe_id,
            )
            phase_timer.mark("critic_3gate", detail=f"clap2={clap2_scorer_mode}")

            # 9. Serato/DJ Tagging & Container Sanitization (status: mastering -> tagging)
            ticket = resolved_store.upsert_job_ticket(
                ticket.model_copy(update={"status": "tagging"})
            )
            dj_server = DJMetadataBridgeMCPServer()
            version_hash = f"v{manifest.output_version}-{manifest.source_sha256[:12]}"
            auto_hotcue_objs: list[Any] | None = None
            if auto_serato_hotcues:
                if extended_hotcues:
                    auto_hotcue_objs = list(extended_hotcues)
                else:
                    with contextlib.suppress(Exception):
                        bg_analysis = extract_beatgrid_and_hotcues(
                            master_result.output_path,
                            fallback_bpm=master_result.dsp_report.bpm,
                        )
                        auto_hotcue_objs = list(bg_analysis.hotcues)
            metadata_plan = dj_server.build_metadata_plan_from_analysis(
                master_result.dsp_report,
                version_hash=version_hash,
                export_formats=["aiff", "mp3"],
                hotcues=auto_hotcue_objs,
            )
            tagged_aiff_path = ws.path("output", aiff_remote_name)
            tag_res = dj_server.sanitize_and_tag_audio(
                master_result.output_path,
                metadata_plan,
                report=master_result.dsp_report,
                output_path=tagged_aiff_path,
                hotcues=auto_hotcue_objs,
            )
            hotcues_for_summary = list(tag_res.get("hotcues") or [])

            # 9b. HARD PRE-UPLOAD AUDIO INTEGRITY GATE (NEVER upload static/white noise to Drive!)
            from packages.mcp_dsp_analyzer import audit_audio_integrity

            master_integrity = audit_audio_integrity(master_result.output_path)
            synth_artifacts["audio_integrity_passed"] = (
                "true" if master_integrity.passed else "false"
            )
            synth_artifacts["audio_integrity_tonal_p2m_db"] = (
                f"{master_integrity.metrics.get('tonal_peak_to_median_db', 0.0):.2f}"
            )
            synth_artifacts["audio_integrity_flatness"] = (
                f"{master_integrity.metrics.get('median_band_flatness', 0.0):.4f}"
            )
            synth_artifacts["audio_integrity_zcr"] = (
                f"{master_integrity.metrics.get('zcr', 0.0):.4f}"
            )
            if not master_integrity.passed and engine != "dsp_master_only":
                raise AudioIntegrityGateError(
                    "Blocked Google Drive upload: mastered audio failed integrity audit "
                    f"({', '.join(master_integrity.failure_reasons)}; "
                    f"metrics={master_integrity.metrics})"
                )

            # 10. Upload mastered & Serato-tagged deliverables to Google Drive Audio-swarm/Output
            published_aiff = gdrive_server.publish_output_to_drive(
                manifest,
                tagged_aiff_path,
                remote_name=aiff_remote_name,
            )
            aiff_file_id = str(published_aiff["file_id"])
            aiff_link = str(
                published_aiff.get("web_view_link")
                or f"https://drive.google.com/file/d/{aiff_file_id}/view"
            )

            output_artifacts: dict[str, str] = {
                "drive_output_filename": str(published_aiff.get("name", aiff_remote_name)),
                "drive_output_file_id": aiff_file_id,
                "drive_output_link": aiff_link,
                "drive_output_status": "uploaded",
                "staging_b2_key": staging_b2_key,
                "version_hash": version_hash,
                "dsp_bpm": f"{master_result.dsp_report.bpm:.2f}",
                "dsp_key_camelot": master_result.dsp_report.key_camelot,
                "dsp_integrated_lufs": f"{master_result.dsp_report.integrated_lufs:.2f} LUFS",
                "dsp_true_peak_dbtp": f"{master_result.dsp_report.true_peak_dbtp:.2f} dBTP",
                "dsp_crest_factor_db": f"{master_result.dsp_report.crest_factor_db:.2f} dB",
                "dsp_sub_mono_correlation_120hz": (
                    f"{master_result.dsp_report.sub_mono_correlation_120hz:.4f}"
                ),
                **synth_artifacts,
            }

            mp3_remote_name = f"{stem_name}_{genre}_master.mp3"
            tagged_mp3_path = _encode_tagged_mp3(
                tagged_aiff_path,
                ws.path("output", mp3_remote_name),
                metadata_plan,
                master_result.dsp_report,
                hotcues_summary=hotcues_for_summary,
            )
            if tagged_mp3_path is not None:
                published_mp3 = gdrive_server.publish_output_to_drive(
                    manifest,
                    tagged_mp3_path,
                    remote_name=mp3_remote_name,
                )
                mp3_file_id = str(published_mp3["file_id"])
                mp3_link = str(
                    published_mp3.get("web_view_link")
                    or f"https://drive.google.com/file/d/{mp3_file_id}/view"
                )
                output_artifacts["drive_output_mp3_filename"] = str(
                    published_mp3.get("name", mp3_remote_name)
                )
                output_artifacts["drive_output_mp3_file_id"] = mp3_file_id
                output_artifacts["drive_output_mp3_link"] = mp3_link
            with contextlib.suppress(Exception):
                drop2_sec_val: float | None = None
                for hc in hotcues_for_summary:
                    if isinstance(hc, Mapping) and str(hc.get("name", "")) == "Drop 2":
                        pos_ms = float(hc.get("position_ms", 0.0) or 0.0)
                        if pos_ms > 0.0:
                            drop2_sec_val = round(pos_ms / 1000.0, 2)
                            break
                lineage_path = (
                    latest_status_path.parent / "song_versions.json"
                    if latest_status_path is not None
                    else Path("docs/song_versions.json")
                )
                lineage_node = record_song_version_lineage(
                    lineage_path,
                    job_id=str(job_id),
                    parent_job_id=(
                        active_sculpt_plan.parent_job_id
                        if active_sculpt_plan is not None
                        else str(parent_job_id or "")
                    ),
                    filename=output_artifacts.get("drive_output_mp3_filename")
                    or output_artifacts.get("drive_output_filename")
                    or matched_name,
                    genre=genre,
                    engine=engine,
                    sculpt_action=(
                        active_sculpt_plan.sculpt_action
                        if active_sculpt_plan is not None
                        else "origin"
                    ),
                    sculpt_note=(
                        active_sculpt_plan.sculpt_note if active_sculpt_plan is not None else ""
                    ),
                    stem_gains_db=(
                        active_sculpt_plan.stem_gains_db if active_sculpt_plan is not None else None
                    ),
                    drive_file_id=aiff_file_id,
                    drive_mp3_file_id=str(output_artifacts.get("drive_output_mp3_file_id") or ""),
                    drive_mp3_link=str(output_artifacts.get("drive_output_mp3_link") or ""),
                    bpm=float(master_result.dsp_report.bpm or 0.0),
                    key_camelot=str(master_result.dsp_report.key_camelot or ""),
                    drop2_sec=drop2_sec_val,
                    duration_sec=float(duration_sec or 0.0),
                )
                output_artifacts["song_version_label"] = str(
                    lineage_node.get("version_label", "v1")
                )
                output_artifacts["song_root_id"] = str(lineage_node.get("song_root_id", job_id))
            phase_timer.mark("tagging_and_upload")

            # 10b. Auto-export Club Instrumental Dub (drums + bass + other, zero vocals)
            if all(
                k in finisher_stems and finisher_stems[k].is_file()
                for k in ("drums", "bass", "other")
            ):
                try:
                    dub_stems = {k: finisher_stems[k] for k in ("drums", "bass", "other")}
                    dub_hum_wav = ws.path("output", f"{stem_name}_{genre}_dub_humanized.wav")
                    dub_hum_bpm = float(
                        scratch_target_bpm
                        if scratch_remix_active
                        else (compiled_scaps.resolved_bpm or source_dsp_report.bpm or 132.0)
                    )
                    dub_hum_res = humanize_club_stems_mixdown(
                        dub_stems,
                        dub_hum_wav,
                        target_genre=genre,
                        target_band_db=active_crate_target_band_db,
                        dub_vocal_bleed_ref=finisher_stems.get("vocals"),
                        bpm=dub_hum_bpm,
                    )
                    synth_artifacts["club_dub_bleed_suppression_db"] = (
                        f"{dub_hum_res.dub_bleed_suppression_db:.2f}"
                    )
                    output_artifacts["club_dub_bleed_suppression_db"] = (
                        f"{dub_hum_res.dub_bleed_suppression_db:.2f}"
                    )
                    dub_master_input = dub_hum_res.output_path
                    dub_hotcues_summary: list[dict[str, Any]] | None = None
                    if dj_extended_mix and dub_master_input.is_file():
                        dub_ext_bpm = float(
                            compiled_scaps.resolved_bpm or source_dsp_report.bpm or 132.0
                        )
                        dub_ext_res = build_dj_extended_club_mix(
                            dub_master_input,
                            ws.path("output", f"{stem_name}_{genre}_dub_extended.wav"),
                            bpm=dub_ext_bpm,
                            stem_paths=dub_stems,
                            arrangement_mode=resolved_dj_arr_mode,
                        )
                        if dub_ext_res.output_path.is_file():
                            dub_master_input = dub_ext_res.output_path
                            dub_hotcues_summary = [c.to_dict() for c in dub_ext_res.hotcues]
                    dub_master_aiff = ws.path("output", f"{stem_name}_{genre}_dub_master.aiff")
                    dub_master_res = master_for_club(
                        dub_master_input,
                        dub_master_aiff,
                        target_lufs=master_target_lufs,
                        ceiling_dbtp=_DSP_MASTER_ONLY_CEILING_DBTP,
                    )
                    dub_mp3_remote_name = f"{stem_name}_{genre}_dub.mp3"
                    dub_mp3_path = _encode_tagged_mp3(
                        dub_master_res.output_path,
                        ws.path("output", dub_mp3_remote_name),
                        metadata_plan,
                        dub_master_res.dsp_report,
                        hotcues_summary=dub_hotcues_summary,
                    )
                    if dub_mp3_path is not None and dub_mp3_path.is_file():
                        published_dub_mp3 = gdrive_server.publish_output_to_drive(
                            manifest,
                            dub_mp3_path,
                            remote_name=dub_mp3_remote_name,
                        )
                        dub_mp3_file_id = str(published_dub_mp3["file_id"])
                        dub_mp3_link = str(
                            published_dub_mp3.get("web_view_link")
                            or f"https://drive.google.com/file/d/{dub_mp3_file_id}/view"
                        )
                        dub_mp3_name = str(published_dub_mp3.get("name", dub_mp3_remote_name))
                        synth_artifacts["drive_output_dub_mp3_filename"] = dub_mp3_name
                        synth_artifacts["drive_output_dub_mp3_file_id"] = dub_mp3_file_id
                        synth_artifacts["drive_output_dub_mp3_link"] = dub_mp3_link
                        output_artifacts["drive_output_dub_mp3_filename"] = dub_mp3_name
                        output_artifacts["drive_output_dub_mp3_file_id"] = dub_mp3_file_id
                        output_artifacts["drive_output_dub_mp3_link"] = dub_mp3_link
                except Exception as dub_exc:
                    dub_err = sanitize_error_message(dub_exc, source_env)[:240]
                    synth_artifacts["club_dub_export_error"] = dub_err
                    output_artifacts["club_dub_export_error"] = dub_err
                phase_timer.mark("club_dub_export")
            elif (
                scratch_remix_active
                and scratch_carved_inst_wav is not None
                and scratch_carved_inst_wav.is_file()
            ):
                # Wave 37: Zero-GPU pure ghost-free Club Dub MP3 from pre-vocal scratch beat
                try:
                    dub_master_aiff = ws.path("output", f"{stem_name}_{genre}_dub_master.aiff")
                    dub_master_res = master_for_club(
                        scratch_carved_inst_wav,
                        dub_master_aiff,
                        target_lufs=master_target_lufs,
                        ceiling_dbtp=_DSP_MASTER_ONLY_CEILING_DBTP,
                    )
                    dub_mp3_remote_name = f"{stem_name}_{genre}_dub.mp3"
                    dub_mp3_path = _encode_tagged_mp3(
                        dub_master_res.output_path,
                        ws.path("output", dub_mp3_remote_name),
                        metadata_plan,
                        dub_master_res.dsp_report,
                        hotcues_summary=hotcues_for_summary,
                    )
                    if dub_mp3_path is not None and dub_mp3_path.is_file():
                        published_dub_mp3 = gdrive_server.publish_output_to_drive(
                            manifest,
                            dub_mp3_path,
                            remote_name=dub_mp3_remote_name,
                        )
                        dub_mp3_file_id = str(published_dub_mp3["file_id"])
                        dub_mp3_link = str(
                            published_dub_mp3.get("web_view_link")
                            or f"https://drive.google.com/file/d/{dub_mp3_file_id}/view"
                        )
                        dub_mp3_name = str(published_dub_mp3.get("name", dub_mp3_remote_name))
                        synth_artifacts["drive_output_dub_mp3_filename"] = dub_mp3_name
                        synth_artifacts["drive_output_dub_mp3_file_id"] = dub_mp3_file_id
                        synth_artifacts["drive_output_dub_mp3_link"] = dub_mp3_link
                        output_artifacts["drive_output_dub_mp3_filename"] = dub_mp3_name
                        output_artifacts["drive_output_dub_mp3_file_id"] = dub_mp3_file_id
                        output_artifacts["drive_output_dub_mp3_link"] = dub_mp3_link
                        output_artifacts["club_dub_source"] = "scratch_pre_vocal_instrumental"
                except Exception as dub_exc:
                    dub_err = sanitize_error_message(dub_exc, source_env)[:240]
                    synth_artifacts["club_dub_export_error"] = dub_err
                    output_artifacts["club_dub_export_error"] = dub_err
                phase_timer.mark("club_dub_export")

            # 10c. Zero-extra-GPU DJ Vocal Acapella MP3 + Lossless 4-Stem FLAC & Rekordbox XML Pack
            if finisher_stems:
                try:
                    dj_pack_artifacts = _export_dj_acapella_and_stems_pack(
                        finisher_stems=finisher_stems,
                        ws=ws,
                        stem_name=stem_name,
                        genre=genre,
                        metadata_plan=metadata_plan,
                        dsp_report=master_result.dsp_report,
                        hotcues_summary=hotcues_for_summary,
                        manifest=manifest,
                        gdrive_server=gdrive_server,
                        export_stems_pack=bool(export_stems_pack),
                    )
                    if dj_pack_artifacts:
                        synth_artifacts.update(dj_pack_artifacts)
                        output_artifacts.update(dj_pack_artifacts)
                except Exception as dj_pack_exc:
                    dj_pack_err = sanitize_error_message(dj_pack_exc, source_env)[:240]
                    synth_artifacts["dj_stems_pack_error"] = dj_pack_err
                    output_artifacts["dj_stems_pack_error"] = dj_pack_err
                phase_timer.mark("dj_stems_and_acapella")
            elif (
                scratch_remix_active
                and scratch_aligned_vocal_wav is not None
                and scratch_aligned_vocal_wav.is_file()
            ):
                # Wave 37: Zero-extra-GPU BPM-locked Studio Acapella MP3 from scratch vocal lane
                try:
                    acapella_remote_name = f"{stem_name}_{genre}_acapella.mp3"
                    acapella_mp3_path = _encode_tagged_mp3(
                        scratch_aligned_vocal_wav,
                        ws.path("output", acapella_remote_name),
                        metadata_plan,
                        master_result.dsp_report,
                        hotcues_summary=hotcues_for_summary,
                    )
                    if acapella_mp3_path is not None and acapella_mp3_path.is_file():
                        published_aca = gdrive_server.publish_output_to_drive(
                            manifest,
                            acapella_mp3_path,
                            remote_name=acapella_remote_name,
                        )
                        aca_id = str(published_aca["file_id"])
                        aca_link = str(
                            published_aca.get("web_view_link")
                            or f"https://drive.google.com/file/d/{aca_id}/view"
                        )
                        aca_name = str(published_aca.get("name", acapella_remote_name))
                        synth_artifacts["drive_output_acapella_mp3_filename"] = aca_name
                        synth_artifacts["drive_output_acapella_mp3_file_id"] = aca_id
                        synth_artifacts["drive_output_acapella_mp3_link"] = aca_link
                        output_artifacts["drive_output_acapella_mp3_filename"] = aca_name
                        output_artifacts["drive_output_acapella_mp3_file_id"] = aca_id
                        output_artifacts["drive_output_acapella_mp3_link"] = aca_link
                except Exception as aca_exc:
                    aca_err = sanitize_error_message(aca_exc, source_env)[:240]
                    synth_artifacts["dj_stems_pack_error"] = aca_err
                    output_artifacts["dj_stems_pack_error"] = aca_err
                phase_timer.mark("dj_stems_and_acapella")

            if export_dettato_midi and symbolic_midi_path is None:
                dettato_midi_out = ws.path("output", f"{stem_name}_{genre}_dettato.mid")
                dettato_conf_out = ws.path("output", f"{stem_name}_{genre}_dettato_conf.json")
                dettato_res = transcribe_audio_to_multitrack_midi(
                    master_result.output_path,
                    dettato_midi_out,
                    confidence_json_path=dettato_conf_out,
                    bpm_hint=float(master_result.dsp_report.bpm),
                )
                if dettato_res.applied and dettato_midi_out.is_file():
                    symbolic_midi_path = dettato_midi_out
                dettato_midi_telemetry_for_summary = dettato_res.to_dict()

            if symbolic_midi_path is not None and symbolic_midi_path.is_file():
                midi_remote_name = (
                    f"{stem_name}_{genre}_dettato.mid"
                    if dettato_midi_telemetry_for_summary is not None
                    else f"{stem_name}_{genre}_groove.mid"
                )
                published_midi = gdrive_server.publish_output_to_drive(
                    manifest,
                    symbolic_midi_path,
                    remote_name=midi_remote_name,
                )
                midi_file_id = str(published_midi["file_id"])
                midi_link = str(
                    published_midi.get("web_view_link")
                    or f"https://drive.google.com/file/d/{midi_file_id}/view"
                )
                output_artifacts["drive_output_midi_filename"] = str(
                    published_midi.get("name", midi_remote_name)
                )
                output_artifacts["drive_output_midi_file_id"] = midi_file_id
                output_artifacts["drive_output_midi_link"] = midi_link

            if stem_drive_upload_files:
                stem_upload_map = (
                    (
                        "stems_zip",
                        f"{stem_name}_stems.zip",
                        "stems_link",
                        "drive_output_stems_link",
                    ),
                    (
                        "vocals",
                        f"{stem_name}_vocals.wav",
                        "vocals_link",
                        "drive_output_vocals_link",
                    ),
                    (
                        "instrumental",
                        f"{stem_name}_instrumental.wav",
                        "instrumental_link",
                        "drive_output_instrumental_link",
                    ),
                )
                for local_key, remote_name, summary_key, artifact_key in stem_upload_map:
                    local_path = stem_drive_upload_files.get(local_key)
                    if local_path is not None and local_path.is_file():
                        published_stem = gdrive_server.publish_output_to_drive(
                            manifest,
                            local_path,
                            remote_name=remote_name,
                        )
                        stem_fid = str(published_stem["file_id"])
                        stem_link = str(
                            published_stem.get("web_view_link")
                            or f"https://drive.google.com/file/d/{stem_fid}/view"
                        )
                        output_artifacts[artifact_key] = stem_link
                        if stems_artifacts_for_summary is not None:
                            stems_artifacts_for_summary[summary_key] = stem_link

            # 11. Finalize JobTicket (status: tagging -> completed)
            ticket = resolved_store.upsert_job_ticket(
                ticket.model_copy(
                    update={
                        "status": "completed",
                        "output_artifacts": output_artifacts,
                    }
                )
            )

        stage_timings_snapshot = phase_timer.to_dict()
        b2_egress_guard = _build_b2_egress_guard(
            staged_bytes=b2_staged_bytes,
            egress_bytes=b2_egress_bytes,
            staging_provider=active_staging_provider,
        )
        updated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        summary_md = render_summary_markdown(
            ticket,
            manifest=manifest,
            verdict=verdict_for_summary,
            dsp_report=dsp_report_for_summary,
            route_decision=decision,
            tutorial_youtube_url=canonical_tutorial_url,
            flow_music_source_url=cleaned_flow_url,
            engine_used=engine_used,
            execution_mode="live",
            live_readiness=readiness_line,
            neural_synthesis_note=neural_synth_note,
            neural_execution=neural_execution_for_summary,
            batch_id=cleaned_batch_id,
            gemini_critic_fallback_note=gemini_critic_fallback_note,
            sound_cluster=sound_cluster_for_summary,
            retake_at_sec=parsed_retake_sec,
            hotcues=hotcues_for_summary,
            stems_artifacts=stems_artifacts_for_summary,
            inpaint_window=inpaint_window_for_summary,
            saved_palette=saved_palette_for_summary,
            quality_mode=resolved_quality_mode,
            candidate_ranking=candidate_ranking_for_summary,
            taste_brain=taste_brain_for_summary,
            stemfx_telemetry=stemfx_telemetry_for_summary,
            universr_telemetry=universr_telemetry_for_summary,
            dettato_midi_telemetry=dettato_midi_telemetry_for_summary,
            stage_timings_sec=stage_timings_snapshot,
            timestamp_utc=updated_utc,
        )
        written_path = write_summary_markdown(summary_path, summary_md)
        telemetry = build_telemetry_payload(
            ticket,
            manifest=manifest,
            verdict=verdict_for_summary,
            dsp_report=dsp_report_for_summary,
            route_decision=decision,
            readiness=readiness,
            live_readiness_summary=readiness_line,
            injected_drive=drive_client is not None,
            injected_b2=b2_client is not None,
            injected_neon=hive_mind_store is not None,
            engine_requested=engine,
            engine_used=engine_used,
            execution_mode="live",
            tutorial_youtube_url=canonical_tutorial_url,
            flow_music_source_url=cleaned_flow_url,
            neural_synthesis_status=neural_synth_status,
            neural_synthesis_mode=neural_synth_mode,
            neural_synthesis_gpu=neural_synth_gpu,
            neural_synthesis_elapsed_sec=neural_synth_elapsed_sec,
            neural_synthesis_note=neural_synth_note,
            neural_execution=neural_execution_for_summary,
            batch_id=cleaned_batch_id,
            staging_provider=active_staging_provider,
            gemini_critic_fallback_note=gemini_critic_fallback_note,
            clap2_scorer_mode=clap2_scorer_mode,
            clap2_tunejury_score=clap2_tunejury_score,
            clap2_fallback_reason=clap2_fallback_reason,
            sound_cluster=sound_cluster_for_summary,
            retake_at_sec=parsed_retake_sec,
            hotcues=hotcues_for_summary,
            stems_artifacts=stems_artifacts_for_summary,
            inpaint_window=inpaint_window_for_summary,
            saved_palette=saved_palette_for_summary,
            quality_mode=resolved_quality_mode,
            candidate_ranking=candidate_ranking_for_summary,
            taste_brain=taste_brain_for_summary,
            stemfx_telemetry=stemfx_telemetry_for_summary,
            universr_telemetry=universr_telemetry_for_summary,
            dettato_midi_telemetry=dettato_midi_telemetry_for_summary,
            stage_timings_sec=stage_timings_snapshot,
            b2_egress_guard=b2_egress_guard,
            started_utc=started_utc,
            timestamp_utc=updated_utc,
            env=source_env,
        )
        written_latest, written_history = write_telemetry_json(
            telemetry,
            latest_status_path=resolved_latest_path,
            run_history_path=resolved_history_path,
            env=source_env,
        )
        return OrchestratorRunResult(
            ticket=ticket,
            route_decision=decision,
            summary_markdown=summary_md,
            summary_path=written_path,
            verdict=verdict_for_summary,
            latest_status_path=written_latest,
            run_history_path=written_history,
        )
    except Exception as exc:
        err_msg = sanitize_error_message(exc, source_env)
        failed_ticket = ticket.model_copy(update={"status": "failed"})
        if resolved_store is not None and lease_acquired:
            with contextlib.suppress(Exception):
                failed_ticket = resolved_store.upsert_job_ticket(failed_ticket)
        _write_failure_summary(
            summary_path=summary_path,
            latest_status_path=resolved_latest_path,
            run_history_path=resolved_history_path,
            ticket=failed_ticket,
            route_decision=decision,
            execution_mode="live",
            live_readiness=readiness_line,
            readiness=readiness,
            error_message=err_msg,
            manifest=manifest_for_summary,
            filename=filename,
            target_genre=genre,
            rights_confirmed=rights_confirmed,
            private_unreleased=private_unreleased,
            dsp_report=dsp_report_for_summary,
            verdict=verdict_for_summary,
            tutorial_youtube_url=canonical_tutorial_url,
            flow_music_source_url=cleaned_flow_url,
            engine_requested=engine,
            engine_used=engine_used,
            neural_synthesis_status=neural_synth_status,
            neural_synthesis_mode=neural_synth_mode,
            neural_synthesis_gpu=neural_synth_gpu,
            neural_synthesis_elapsed_sec=neural_synth_elapsed_sec,
            neural_synthesis_note=neural_synth_note,
            neural_execution=neural_execution_for_summary,
            batch_id=cleaned_batch_id,
            staging_provider=active_staging_provider,
            gemini_critic_fallback_note=gemini_critic_fallback_note,
            sound_cluster=sound_cluster_for_summary,
            retake_at_sec=parsed_retake_sec,
            hotcues=hotcues_for_summary,
            stems_artifacts=stems_artifacts_for_summary,
            inpaint_window=inpaint_window_for_summary,
            saved_palette=saved_palette_for_summary,
            quality_mode=resolved_quality_mode,
            stage_timings_sec=phase_timer.to_dict(),
            b2_egress_guard=_build_b2_egress_guard(
                staged_bytes=b2_staged_bytes,
                egress_bytes=b2_egress_bytes,
                staging_provider=active_staging_provider,
            ),
            started_utc=started_utc,
            injected_drive=drive_client is not None,
            injected_b2=b2_client is not None,
            injected_neon=hive_mind_store is not None,
            env=source_env,
        )
        raise
    finally:
        if resolved_b2 is not None and b2_client is None and resolved_b2.provider == "modal_volume":
            for staging_ns in ("staging", "stems", "synth", "refs", "clap2"):
                resolved_b2.cleanup_prefix(f"{staging_ns}/{track_id}")
        if resolved_store is not None and lease_acquired:
            with contextlib.suppress(Exception):
                resolved_store.release_lease(ticket.job_id, lease_owner)
        if owns_drive and resolved_drive is not None:
            resolved_drive.close()
        if owns_store and resolved_store is not None:
            resolved_store.close()


def _parse_bool(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _parse_extra_options_json(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Safely parse `--extra-options-json` into a dict without raising on empty/malformed input."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    cleaned = str(raw).strip()
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _resolve_str_override(explicit: str, extra: Mapping[str, Any], key: str) -> str:
    if explicit.strip():
        return explicit.strip()
    val = extra.get(key)
    if val is None:
        return ""
    return str(val).strip()


def _resolve_bool_override(
    explicit: str,
    extra: Mapping[str, Any],
    key: str,
    *,
    default: bool,
) -> bool:
    if explicit.strip():
        return _parse_bool(explicit)
    if key in extra and extra[key] is not None and str(extra[key]).strip() != "":
        return _parse_bool(extra[key])
    return default


def _resolve_optional_bool_override(
    explicit: str,
    extra: Mapping[str, Any],
    key: str,
) -> bool | None:
    if explicit.strip():
        return _parse_bool(explicit)
    if key in extra and extra[key] is not None and str(extra[key]).strip() != "":
        return _parse_bool(extra[key])
    return None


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
    parser.add_argument(
        "--engine",
        default=DEFAULT_SYNTH_ENGINE,
        choices=list(SYNTH_ENGINE_CHOICES),
        help=(
            "Synthesis engine routing "
            "(ace_music_v1_flash, ace_step_15_xl, ace_step_15_xl_sft, dsp_master_only)"
        ),
    )
    parser.add_argument(
        "--flow-music-url",
        default="",
        help="Optional Flow Music source/reference URL metadata",
    )
    parser.add_argument(
        "--main-drive-file-id",
        default="",
        help="Optional Google Drive file ID for main input track",
    )
    parser.add_argument(
        "--reference-cluster-json",
        default="[]",
        help="Optional JSON array of up to 5 reference tracks [{filename, drive_file_id, weight}]",
    )
    parser.add_argument(
        "--cluster-matchering-enabled",
        default="",
        help="Enable Matchering 2.0 weighted EQ & dynamics match before club mastering",
    )
    parser.add_argument(
        "--retake-at-sec",
        default="",
        help="Optional timestamp in seconds for ACE Music V1 Flash partial-song retake",
    )
    parser.add_argument(
        "--creative-prompt",
        default="",
        help="Optional producer creative prompt merged with Sound Cluster blueprint",
    )
    parser.add_argument(
        "--pre-clean-vocals",
        default="false",
        help="Run BS-RoFormer / Meta Stem Fission dereverb pre-pass before remix/MRT3",
    )
    parser.add_argument(
        "--separation-mode",
        default="four_stem",
        choices=[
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
        ],
        help=(
            "Stem separation mode "
            "(vocals_inst, four_stem, dereverb_clean_inst, subroformer_4stem_48k, "
            "subroformer_eco_4stem_48k, stem_fission_4stem, stem_fission_large, "
            "stem_fission_fast, stem_fission_full_dereverb, stem_fission_dereverb)"
        ),
    )
    parser.add_argument(
        "--inpaint-start-sec",
        default="",
        help="Start timestamp in seconds for Stable Audio 3 masked inpainting",
    )
    parser.add_argument(
        "--inpaint-end-sec",
        default="",
        help="End timestamp in seconds for Stable Audio 3 masked inpainting",
    )
    parser.add_argument(
        "--save-palette-name",
        default="",
        help="Optional palette name to save Sound Cluster in Neon + docs/sound_palettes.json",
    )
    parser.add_argument(
        "--load-palette-id",
        default="",
        help="Optional saved Sound Palette ID to load when reference_cluster_json is empty",
    )
    parser.add_argument(
        "--auto-serato-hotcues",
        default="true",
        help="Auto-generate phrase-snapped Serato DJ hotcues via Beat This! / onset fallback",
    )
    parser.add_argument(
        "--strict-neural",
        default="true",
        help="Fail loudly instead of silently falling back to DSP if neural weights are not cached",
    )
    parser.add_argument(
        "--remix-strength",
        default="0.65",
        help="Audio-to-audio remix transform strength (0.15 subtle to 0.95 radical)",
    )
    parser.add_argument(
        "--lora-adapter-name",
        default="",
        help="Optional custom LoRA adapter name cached in Modal /models_cache/loras",
    )
    parser.add_argument(
        "--lora-scale",
        default="",
        help="Optional LoRA adapter influence scale (0.0 to 1.0)",
    )
    parser.add_argument(
        "--batch-id",
        default="",
        help="Optional multi-track batch queue identifier tag",
    )
    parser.add_argument(
        "--abc-score-file",
        default="",
        help="Optional local .abc score file path for ACE Music V1 Flash --score conditioning",
    )
    parser.add_argument(
        "--quality-mode",
        default="",
        help="Synthesis quality mode (fast=1x, studio=Best-of-2, master=Best-of-3)",
    )
    parser.add_argument(
        "--auto-apply-taste",
        default="",
        help="Auto-inject learned producer taste traits and per-genre defaults (true/false)",
    )
    parser.add_argument(
        "--stemfx-transfer",
        default="",
        help="Apply StemFX per-stem mixing FX transfer from Sound Cluster refs (true/false)",
    )
    parser.add_argument(
        "--lavasr-vocal-restore",
        default="",
        help="Apply LavaSR v2 48 kHz restoration exclusively to isolated vocal stems (true/false)",
    )
    parser.add_argument(
        "--universr-pre-restore",
        default="",
        help="Run UniverSR 48 kHz full-mix super-resolution before remixing (true/false)",
    )
    parser.add_argument(
        "--export-dettato-midi",
        default="",
        help="Export Dettato Apache-2.0 4-track MIDI (.mid) to Drive /Output (true/false)",
    )
    parser.add_argument(
        "--club-humanizer",
        default="",
        help=(
            "Run post-synthesis De-AI Club Humanizer before club mastering "
            "(true/false; empty defaults ON for neural engines)"
        ),
    )
    parser.add_argument(
        "--club-humanize-stems",
        default="",
        help=(
            "Split AI output via Meta Stem Fission for per-stem kick sidechain & "
            "drum/vocal/bass humanization (true/false)"
        ),
    )
    parser.add_argument(
        "--dj-extended-mix",
        default="",
        help=(
            "Wrap track with beat-locked 16-bar DJ Intro & Outro + "
            "exact Serato hotcues (true/false)"
        ),
    )
    parser.add_argument(
        "--export-stems-pack",
        default="",
        help=(
            "Export zero-extra-GPU DJ Vocal Acapella MP3 + lossless 4-Stem FLAC & "
            "Rekordbox XML ZIP whenever 4 stems are available (true/false, default true)"
        ),
    )
    parser.add_argument(
        "--studio-mode",
        default="",
        help="Optional Studio workflow mode (create, remix, flow, master, autopilot)",
    )
    parser.add_argument(
        "--allow-noncommercial-private-prep",
        default="",
        help="Explicit opt-in for quarantined CC-BY-NC private DJ prep tools (true/false)",
    )
    parser.add_argument(
        "--lyrics",
        default="",
        help="Optional vocal lyrics text passed to ACE-Step 1.5 XL",
    )
    parser.add_argument(
        "--taste-memory-path",
        default="",
        help="Optional path to docs/taste_memory.json for learned taste profile loading",
    )
    parser.add_argument(
        "--extra-options-json",
        default="{}",
        help=(
            "Optional JSON object overriding advanced flags when unset "
            "(e.g. main_drive_file_id, retake_at_sec, lora_adapter_name, batch_id, abc_score, "
            "quality_mode, auto_apply_taste, stemfx_transfer, lavasr_vocal_restore, "
            "universr_pre_restore, export_dettato_midi, club_humanizer, club_humanize_stems, "
            "dj_extended_mix, export_stems_pack, studio_mode)"
        ),
    )
    parser.add_argument("--palettes-json-path", default="")
    parser.add_argument("--workload", default="drop_preview_16bar")
    parser.add_argument("--summary-path", default="SUMMARY.md")
    parser.add_argument("--latest-status-path", default="")
    parser.add_argument("--run-history-path", default="")
    parser.add_argument(
        "--require-live",
        action="store_true",
        help="Fail loudly instead of falling back to offline_dry_run when creds are absent",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    extra_opts = _parse_extra_options_json(args.extra_options_json)

    rights_ok = _parse_bool(args.rights_confirmed)
    is_private = _parse_bool(args.private_unreleased)
    matchering_ok = _resolve_bool_override(
        args.cluster_matchering_enabled,
        extra_opts,
        "cluster_matchering_enabled",
        default=True,
    )
    pre_clean_ok = _parse_bool(args.pre_clean_vocals)
    auto_hotcues_ok = _parse_bool(args.auto_serato_hotcues)
    strict_neural_ok = _parse_bool(args.strict_neural)
    auto_apply_taste_ok = _resolve_bool_override(
        args.auto_apply_taste,
        extra_opts,
        "auto_apply_taste",
        default=True,
    )
    stemfx_ok = _resolve_bool_override(
        args.stemfx_transfer,
        extra_opts,
        "stemfx_transfer",
        default=False,
    )
    lavasr_ok = _resolve_bool_override(
        args.lavasr_vocal_restore,
        extra_opts,
        "lavasr_vocal_restore",
        default=False,
    )
    universr_ok = _resolve_bool_override(
        args.universr_pre_restore,
        extra_opts,
        "universr_pre_restore",
        default=False,
    )
    dettato_midi_ok = _resolve_bool_override(
        args.export_dettato_midi,
        extra_opts,
        "export_dettato_midi",
        default=False,
    )
    club_humanizer_opt = _resolve_optional_bool_override(
        args.club_humanizer,
        extra_opts,
        "club_humanizer",
    )
    club_humanize_stems_ok = _resolve_bool_override(
        args.club_humanize_stems,
        extra_opts,
        "club_humanize_stems",
        default=False,
    )
    dj_extended_mix_ok = _resolve_bool_override(
        args.dj_extended_mix,
        extra_opts,
        "dj_extended_mix",
        default=False,
    )
    export_stems_pack_ok = _resolve_bool_override(
        args.export_stems_pack,
        extra_opts,
        "export_stems_pack",
        default=True,
    )
    resolved_studio_mode = _resolve_str_override(args.studio_mode, extra_opts, "studio_mode")
    noncommercial_ok = _resolve_bool_override(
        args.allow_noncommercial_private_prep,
        extra_opts,
        "allow_noncommercial_private_prep",
        default=False,
    )

    resolved_quality_mode = (
        _resolve_str_override(args.quality_mode, extra_opts, "quality_mode") or "fast"
    )
    resolved_lyrics = _resolve_str_override(args.lyrics, extra_opts, "lyrics")
    resolved_taste_mem_str = _resolve_str_override(
        args.taste_memory_path, extra_opts, "taste_memory_path"
    )
    resolved_taste_mem_path = Path(resolved_taste_mem_str) if resolved_taste_mem_str else None

    resolved_tutorial_url = _resolve_str_override(
        args.tutorial_youtube_url, extra_opts, "tutorial_youtube_url"
    )
    resolved_flow_url = _resolve_str_override(
        args.flow_music_url, extra_opts, "flow_music_source_url"
    )
    resolved_main_drive_id = _resolve_str_override(
        args.main_drive_file_id, extra_opts, "main_drive_file_id"
    )
    resolved_retake_sec = _resolve_str_override(args.retake_at_sec, extra_opts, "retake_at_sec")
    resolved_inpaint_start = _resolve_str_override(
        args.inpaint_start_sec, extra_opts, "inpaint_start_sec"
    )
    resolved_inpaint_end = _resolve_str_override(
        args.inpaint_end_sec, extra_opts, "inpaint_end_sec"
    )
    resolved_lora_adapter = _resolve_str_override(
        args.lora_adapter_name, extra_opts, "lora_adapter_name"
    )
    resolved_lora_scale = _resolve_str_override(args.lora_scale, extra_opts, "lora_scale") or "0.75"
    resolved_batch_id = _resolve_str_override(args.batch_id, extra_opts, "batch_id")

    resolved_abc_score = str(extra_opts.get("abc_score", "")).strip()
    if str(args.abc_score_file).strip():
        abc_path = Path(str(args.abc_score_file).strip())
        if abc_path.is_file():
            resolved_abc_score = abc_path.read_text(encoding="utf-8")
    raw_abc_strategy = str(extra_opts.get("abc_contour_strategy", "core_preserving")).strip()
    resolved_abc_strategy: ContourStrategy = (
        raw_abc_strategy if raw_abc_strategy in CONTOUR_STRATEGIES else "core_preserving"
    )
    raw_abc_reharm = str(extra_opts.get("abc_reharmonize_mode", "keep_chords")).strip()
    resolved_abc_reharm: ReharmonizeMode = (
        raw_abc_reharm if raw_abc_reharm in REHARMONIZE_MODES else "keep_chords"
    )
    raw_abc_ins = str(extra_opts.get("abc_ins_track_mode", "clear_to_rests")).strip()
    resolved_abc_ins: InsTrackMode = (
        raw_abc_ins if raw_abc_ins in INS_TRACK_MODES else "clear_to_rests"
    )
    resolved_abc_core_sim = _parse_clamped_float(
        extra_opts.get("abc_core_similarity", 0.30), default=0.30, min_value=0.0, max_value=1.0
    )
    resolved_abc_var = _parse_clamped_float(
        extra_opts.get("abc_variation_strength", 0.65), default=0.65, min_value=0.30, max_value=1.0
    )
    resolved_abc_jitter = _parse_clamped_float(
        extra_opts.get("abc_rhythm_jitter", 0.00), default=0.00, min_value=0.0, max_value=0.50
    )
    try:
        resolved_abc_seed = int(extra_opts.get("abc_seed", 42))
    except (TypeError, ValueError):
        resolved_abc_seed = 42

    resolved_create_duration_sec: float | None = None
    raw_create_dur = extra_opts.get("duration_sec")
    if raw_create_dur is not None and str(raw_create_dur).strip():
        try:
            parsed_dur = float(raw_create_dur)
            if parsed_dur > 0.0:
                resolved_create_duration_sec = parsed_dur
        except (TypeError, ValueError):
            resolved_create_duration_sec = None

    resolved_lyria_prev_id = str(extra_opts.get("lyria_previous_interaction_id", "")).strip()
    resolved_vocal_mode = str(extra_opts.get("vocal_mode", "") or "").strip().lower() or None
    resolved_melodic_density = (
        str(extra_opts.get("melodic_density", "") or "").strip().lower() or None
    )
    resolved_target_bpm: float | None = None
    raw_target_bpm = extra_opts.get("target_bpm")
    if raw_target_bpm is not None and str(raw_target_bpm).strip():
        try:
            cand_bpm = float(raw_target_bpm)
            if 60.0 <= cand_bpm <= 200.0:
                resolved_target_bpm = cand_bpm
        except (TypeError, ValueError):
            resolved_target_bpm = None

    resolved_remix_from_scratch = _resolve_bool_override(
        "", extra_opts, "remix_from_scratch", default=False
    )
    resolved_remix_vocal_mode = str(
        extra_opts.get("remix_vocal_mode", "full_acapella") or "full_acapella"
    ).strip()
    resolved_remix_vocal_gain_db = _parse_clamped_float(
        extra_opts.get("remix_vocal_gain_db", 0.0), default=0.0, min_value=-6.0, max_value=6.0
    )
    resolved_remix_vocal_drop_stop = _resolve_bool_override(
        "", extra_opts, "remix_vocal_drop_stop", default=True
    )
    resolved_sculpt_action = str(extra_opts.get("sculpt_action", "") or "").strip()
    resolved_sculpt_note = str(extra_opts.get("sculpt_note", "") or "").strip()
    resolved_parent_job_id = str(extra_opts.get("parent_job_id", "") or "").strip()
    resolved_stem_gains_db = parse_stem_gains_db(extra_opts.get("stem_gains_db"))
    resolved_extra_bass_punch = _resolve_bool_override(
        "", extra_opts, "extra_bass_punch", default=False
    )
    resolved_extra_dub_space = _resolve_bool_override(
        "", extra_opts, "extra_dub_space", default=False
    )
    resolved_parent_drop2_sec: float | None = None
    raw_drop2 = extra_opts.get("parent_drop2_sec")
    if raw_drop2 is not None and str(raw_drop2).strip():
        try:
            d2_val = float(raw_drop2)
            if d2_val > 0.0:
                resolved_parent_drop2_sec = d2_val
        except (TypeError, ValueError):
            resolved_parent_drop2_sec = None
    if not resolved_main_drive_id:
        resolved_main_drive_id = str(extra_opts.get("source_drive_file_id", "") or "").strip()

    genre: TargetGenre = args.genre
    engine: SynthEngineChoice = args.engine
    workload: WorkloadType = args.workload
    latest_path = Path(args.latest_status_path) if args.latest_status_path.strip() else None
    history_path = Path(args.run_history_path) if args.run_history_path.strip() else None
    palettes_path = Path(args.palettes_json_path) if args.palettes_json_path.strip() else None

    try:
        result = run_cli_orchestration(
            filename=args.filename,
            genre=genre,
            rights_confirmed=rights_ok,
            private_unreleased=is_private,
            workload=workload,
            engine=engine,
            summary_path=Path(args.summary_path),
            latest_status_path=latest_path,
            run_history_path=history_path,
            palettes_json_path=palettes_path,
            tutorial_youtube_url=resolved_tutorial_url,
            flow_music_source_url=resolved_flow_url,
            main_drive_file_id=resolved_main_drive_id,
            reference_cluster_json=args.reference_cluster_json,
            cluster_matchering_enabled=matchering_ok,
            retake_at_sec=resolved_retake_sec,
            creative_prompt=args.creative_prompt,
            pre_clean_vocals=pre_clean_ok,
            separation_mode=args.separation_mode,
            inpaint_start_sec=resolved_inpaint_start,
            inpaint_end_sec=resolved_inpaint_end,
            save_palette_name=args.save_palette_name,
            load_palette_id=args.load_palette_id,
            auto_serato_hotcues=auto_hotcues_ok,
            strict_neural=strict_neural_ok,
            remix_strength=args.remix_strength,
            lora_adapter_name=resolved_lora_adapter,
            lora_scale=resolved_lora_scale,
            batch_id=resolved_batch_id,
            abc_score=resolved_abc_score,
            abc_contour_strategy=resolved_abc_strategy,
            abc_core_similarity=resolved_abc_core_sim,
            abc_variation_strength=resolved_abc_var,
            abc_rhythm_jitter=resolved_abc_jitter,
            abc_reharmonize_mode=resolved_abc_reharm,
            abc_ins_track_mode=resolved_abc_ins,
            abc_seed=resolved_abc_seed,
            quality_mode=resolved_quality_mode,
            auto_apply_taste=auto_apply_taste_ok,
            stemfx_transfer=stemfx_ok,
            lavasr_vocal_restore=lavasr_ok,
            universr_pre_restore=universr_ok,
            export_dettato_midi=dettato_midi_ok,
            club_humanizer=club_humanizer_opt,
            club_humanize_stems=club_humanize_stems_ok,
            studio_drum_anchor=_parse_bool(extra_opts.get("studio_drum_anchor", False)),
            enable_v3_daw_resynth=_parse_bool(extra_opts.get("enable_v3_daw_resynth", False)),
            dj_extended_mix=dj_extended_mix_ok,
            export_stems_pack=export_stems_pack_ok,
            vocal_mode=resolved_vocal_mode,
            melodic_density=resolved_melodic_density,
            target_bpm=resolved_target_bpm,
            create_duration_sec=resolved_create_duration_sec,
            remix_from_scratch=resolved_remix_from_scratch,
            remix_vocal_mode=resolved_remix_vocal_mode,
            remix_vocal_gain_db=resolved_remix_vocal_gain_db,
            remix_vocal_drop_stop=resolved_remix_vocal_drop_stop,
            sculpt_action=resolved_sculpt_action,
            sculpt_note=resolved_sculpt_note,
            parent_job_id=resolved_parent_job_id,
            stem_gains_db=resolved_stem_gains_db,
            extra_bass_punch=resolved_extra_bass_punch,
            extra_dub_space=resolved_extra_dub_space,
            parent_drop2_sec=resolved_parent_drop2_sec,
            studio_mode=resolved_studio_mode,
            allow_noncommercial_private_prep=noncommercial_ok,
            lyrics=resolved_lyrics,
            lyria_previous_interaction_id=resolved_lyria_prev_id,
            taste_memory_path=resolved_taste_mem_path,
            require_live=bool(args.require_live),
        )
    except Exception as exc:
        print(
            f"Audio-swarm orchestration failed: {sanitize_error_message(exc)}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Orchestrated job {result.ticket.job_id}: tier={result.route_decision.compute_tier} "
        f"status={result.ticket.status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
