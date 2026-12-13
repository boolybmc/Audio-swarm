"""Frozen Pydantic v2 contract schemas for the Audio-swarm platform."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TargetGenre = Literal["uk_garage", "speed_garage", "bassline", "tech_house"]
SegmentLabel = Literal["intro", "verse", "build", "drop", "break", "outro"]
SynthesisEngine = Literal[
    "ace_step_15_xl_sft",
    "ace_step_15_xl_base",
    "diffrhythm_plus",
    "stable_audio_sfx",
]
SynthesisMode = Literal["cover", "repaint", "lego", "vocal_to_bgm"]
SynthesisStage = Literal["drop_preview_16bar", "full_render"]
JobStatus = Literal[
    "queued",
    "analyzing",
    "synthesizing",
    "critiquing",
    "mastering",
    "tagging",
    "completed",
    "failed",
    "pending_manual_colab",
]
ComputeTier = Literal[
    "modal_l4",
    "modal_a10g",
    "modal_a100",
    "kaggle_t4x2",
    "hf_zerogpu",
    "manual_colab",
]
ExportFormat = Literal["aiff", "wav", "mp3"]

_CAMELOT_RE = re.compile(r"^(?:[1-9]|1[0-2])[AB]$")
_RGB_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _validate_camelot_key(value: str) -> str:
    if not _CAMELOT_RE.fullmatch(value):
        raise ValueError(f"Invalid Camelot key '{value}'; expected 1A-12B (e.g. '8A', '12B')")
    return value


class FrozenContractModel(BaseModel):
    """Base contract model enforcing immutability and strict field validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TrackManifest(FrozenContractModel):
    """Immutable metadata and rights attestation manifest for an ingested audio track."""

    track_id: UUID
    source_drive_file_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=1)
    original_filename: str = Field(min_length=1)
    staging_b2_key: str = Field(min_length=1)
    sample_rate: int = Field(default=48000, gt=0)
    duration_sec: float = Field(gt=0.0)
    rights_attestation_confirmed: bool
    is_private_unreleased: bool = True
    target_genre: TargetGenre
    output_version: int = Field(default=1, ge=1)

    @field_validator("rights_attestation_confirmed")
    @classmethod
    def _require_rights_attestation(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("rights_attestation_confirmed must be True")
        return value


class SegmentMarker(FrozenContractModel):
    """Structural arrangement segment aligned to seconds and bar boundaries."""

    label: SegmentLabel
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    start_bar: int = Field(ge=0)
    end_bar: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> SegmentMarker:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec")
        if self.end_bar <= self.start_bar:
            raise ValueError("end_bar must be strictly greater than start_bar")
        return self


class DSPAnalysisReport(FrozenContractModel):
    """Deterministic DSP, rhythm, key, loudness, and stem analysis report."""

    bpm: float = Field(gt=0.0)
    bpm_confidence: float = Field(ge=0.0, le=1.0)
    downbeat_sec: float = Field(ge=0.0)
    beat_grid_sec: list[float]
    swing_ratio_pct: float = Field(ge=45.0, le=75.0)
    key_camelot: str
    key_musical: str = Field(min_length=1)
    sub_mono_correlation_120hz: float = Field(ge=-1.0, le=1.0)
    integrated_lufs: float
    true_peak_dbtp: float
    crest_factor_db: float
    structural_segments: list[SegmentMarker] = Field(default_factory=list)
    stem_b2_keys: dict[str, str] = Field(default_factory=dict)

    @field_validator("key_camelot")
    @classmethod
    def _check_camelot_key(cls, value: str) -> str:
        return _validate_camelot_key(value)


class GenreRecipe(FrozenContractModel):
    """Production template and Hive Mind knowledge entry for a target club genre."""

    recipe_id: UUID
    genre: TargetGenre
    source_url: str = Field(min_length=1)
    bpm_range: tuple[float, float]
    swing_pct_range: tuple[float, float]
    target_lufs: float
    drum_pattern_notes: str = Field(min_length=1)
    bass_synth_patch: dict[str, Any]
    mixing_chain: list[dict[str, Any]]
    arrangement_bars: dict[str, int]
    embedding: list[float] | None = None

    @field_validator("bpm_range")
    @classmethod
    def _validate_bpm_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if low <= 0.0 or high < low:
            raise ValueError("bpm_range must satisfy 0 < min_bpm <= max_bpm")
        return value

    @field_validator("swing_pct_range")
    @classmethod
    def _validate_swing_pct_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if low < 45.0 or high > 75.0 or high < low:
            raise ValueError("swing_pct_range must satisfy 45.0 <= min_swing <= max_swing <= 75.0")
        return value


class SynthesisRequest(FrozenContractModel):
    """Parameters controlling a neural audio re-synthesis or SFX generation run."""

    engine: SynthesisEngine
    mode: SynthesisMode
    cover_strength: float = Field(ge=0.15, le=0.95)
    adapter_id: str | None = None
    repaint_window_sec: tuple[float, float] | None = None
    duration_sec: float = Field(gt=0.0)
    stage: SynthesisStage

    @field_validator("repaint_window_sec")
    @classmethod
    def _validate_repaint_window(
        cls,
        value: tuple[float, float] | None,
    ) -> tuple[float, float] | None:
        if value is not None:
            start, end = value
            if start < 0.0 or end <= start:
                raise ValueError("repaint_window_sec must satisfy 0.0 <= start < end")
        return value

    @model_validator(mode="after")
    def _validate_engine_duration_limits(self) -> SynthesisRequest:
        if self.engine == "stable_audio_sfx" and self.duration_sec > 45.0:
            raise ValueError("stable_audio_sfx duration_sec cannot exceed 45.0 seconds")
        return self


class CriticVerdict(FrozenContractModel):
    """Calibrated 3-Gate Critic evaluation result for a candidate render."""

    dsp_hard_pass: bool
    dsp_failures: list[str] = Field(default_factory=list)
    clap2_anchor_sim: float
    clap2_text_sim: float
    gemini_structure_score: float | None = None
    composite_score: float
    accepted: bool
    actionable_feedback: str


class JobTicket(FrozenContractModel):
    """Orchestration state, compute tier routing, and Neon lease record for a job."""

    job_id: UUID
    track_id: UUID
    status: JobStatus
    compute_tier: ComputeTier
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    retry_count: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    output_artifacts: dict[str, str] = Field(default_factory=dict)


class HotCue(FrozenContractModel):
    """Serato / djay hotcue definition."""

    index: int = Field(ge=0, le=7)
    time_ms: int = Field(ge=0)
    rgb_hex: str
    label: str = Field(min_length=1)

    @field_validator("rgb_hex")
    @classmethod
    def _validate_rgb_hex(cls, value: str) -> str:
        if not _RGB_HEX_RE.fullmatch(value):
            raise ValueError(f"Invalid rgb_hex '{value}'; expected #RRGGBB")
        return value


class DJMetadataPlan(FrozenContractModel):
    """Export and Serato/djay metadata tagging plan for a mastered deliverable."""

    bpm: float = Field(gt=0.0)
    key_camelot: str
    hotcues: list[HotCue] = Field(default_factory=list)
    export_formats: list[ExportFormat] = Field(min_length=1)
    version_hash: str = Field(min_length=1)

    @field_validator("key_camelot")
    @classmethod
    def _check_camelot_key(cls, value: str) -> str:
        return _validate_camelot_key(value)

    @field_validator("hotcues")
    @classmethod
    def _validate_unique_hotcue_indices(cls, value: list[HotCue]) -> list[HotCue]:
        indices = [cue.index for cue in value]
        if len(indices) != len(set(indices)):
            raise ValueError("hotcues indices must be unique")
        return value
