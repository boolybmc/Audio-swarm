"""Harsh 5-Axis Adversarial Audio Critic (Pass 6 + Pass 7 MuseCritic/Audiobox/CLAP2-L).

Scores candidate club mixes across five 0.0-10.0 axes using MuseCritic critique-before-score
field ordering, fused with deterministic Audiobox Aesthetics (`CE`, `CU`, `PC`, `PQ`, CC-BY 4.0)
and `CLAP2-L` (`projects.laion.ai/clap2`) metrics:
1. `groove_pocket`
2. `transformation_originality`
3. `mix_artifact_audit`
4. `arrangement_energy_arc` (with `weak_section_start_sec`)
5. `dj_playability`

Uses `gemini-3.5-flash-lite` native audio upload with strict JSON schema when
`GEMINI_API_KEY` is configured AND `is_private_unreleased=False`.
Strictly skips external API calls and runs a deterministic offline DSP + heuristic
critic whenever offline, on API error, or when `is_private_unreleased=True`.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from packages.club_midside_master import (
    EarPleasureReport,
    measure_psychoacoustic_ear_pleasure,
)
from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import analyze_track, load_stereo_audio, to_mono
from packages.orchestrator.groove_analyzer import (
    GrooveDiagnosticReport,
    ReferenceGrooveProfile,
    diagnose_club_groove,
)
from packages.orchestrator.taste_memory import (
    ProducerTasteProfile,
    load_producer_taste_profile,
)
from packages.workers.clap2_scorer import (
    CLAP2_HF_REPO_ID as CLAP2_HF_REPO_ID,
)
from packages.workers.clap2_scorer import (
    CLAP2_LICENSE as CLAP2_LICENSE,
)
from packages.workers.clap2_scorer import (
    CLAP2_MAX_SEGMENT_SEC as CLAP2_MAX_SEGMENT_SEC,
)
from packages.workers.clap2_scorer import (
    CLAP2_MODEL_ID as CLAP2_MODEL_ID,
)
from packages.workers.clap2_scorer import (
    CLAP2_SAMPLE_RATE_HZ as CLAP2_SAMPLE_RATE_HZ,
)
from packages.workers.clap2_scorer import (
    TUNEJURY_B1L_FILENAME as TUNEJURY_B1L_FILENAME,
)
from packages.workers.clap2_scorer import (
    CLAP2Metrics as CLAP2Metrics,
)
from packages.workers.clap2_scorer import (
    _band_profile_for_clap2 as _band_profile_for_clap2,
)
from packages.workers.clap2_scorer import (
    _encode_clap2_audio_embedding as _encode_clap2_audio_embedding,
)
from packages.workers.clap2_scorer import (
    _load_clap2_mono_32k as _load_clap2_mono_32k,
)
from packages.workers.clap2_scorer import (
    _move_to_device as _move_to_device,
)
from packages.workers.clap2_scorer import (
    _normalize_clap2_text_prompt as _normalize_clap2_text_prompt,
)
from packages.workers.clap2_scorer import (
    _score_clap2_open_clip as _score_clap2_open_clip,
)
from packages.workers.clap2_scorer import (
    _split_audio_for_clap2 as _split_audio_for_clap2,
)
from packages.workers.clap2_scorer import (
    _to_numpy_vector as _to_numpy_vector,
)
from packages.workers.clap2_scorer import (
    compute_clap2_metrics as compute_clap2_metrics,
)
from packages.workers.clap2_scorer import (
    score_tunejury_clap2_head as score_tunejury_clap2_head,
)

MIN_MUTATION_REMIX_STRENGTH = 0.25
MAX_MUTATION_REMIX_STRENGTH = 0.92
ALLOWED_MRT3_ROLES: tuple[str, ...] = ("bass", "percussion", "synth", "groove", "pads")
AUDIOBOX_AESTHETICS_LICENSE = "CC-BY-4.0"
LOSSY_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".m4a", ".ogg", ".aac"})
LOSSY_TRUE_PEAK_RED_FLAG_DBTP = 0.25
CRITIC_PREVIEW_MAX_SEC = 210
CRITIC_PREVIEW_BITRATE = "96k"

# MuseCritic critique-before-score JSON schema:
# `muse_critique_reasoning` is declared FIRST in `properties` and `required` so LLMs
# reason about each axis qualitatively BEFORE emitting numerical scores.
ADVERSARIAL_CRITIC_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "muse_critique_reasoning": {
            "type": "object",
            "properties": {
                "groove_notes": {"type": "string"},
                "originality_notes": {"type": "string"},
                "artifact_notes": {"type": "string"},
                "arrangement_notes": {"type": "string"},
                "dj_playability_notes": {"type": "string"},
            },
            "required": [
                "groove_notes",
                "originality_notes",
                "artifact_notes",
                "arrangement_notes",
                "dj_playability_notes",
            ],
        },
        "groove_pocket": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "transformation_originality": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "mix_artifact_audit": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "arrangement_energy_arc": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "weak_section_start_sec": {"type": ["number", "null"], "minimum": 0.0},
        "weak_section_end_sec": {"type": ["number", "null"], "minimum": 0.0},
        "dj_playability": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "hard_red_flags": {
            "type": "array",
            "items": {"type": "string"},
        },
        "harsh_verdict": {"type": "string"},
        "mutations": {
            "type": "object",
            "properties": {
                "pre_clean_vocals": {"type": "boolean"},
                "remix_strength": {
                    "type": "number",
                    "minimum": MIN_MUTATION_REMIX_STRENGTH,
                    "maximum": MAX_MUTATION_REMIX_STRENGTH,
                },
                "retake_at_sec": {"type": ["number", "null"], "minimum": 0.0},
                "retake_end_sec": {"type": ["number", "null"], "minimum": 0.0},
                "chain_mrt3_role": {"type": ["string", "null"]},
                "prompt_addendum": {"type": "string"},
            },
            "required": [
                "pre_clean_vocals",
                "remix_strength",
                "retake_at_sec",
                "chain_mrt3_role",
                "prompt_addendum",
            ],
        },
    },
    "required": [
        "muse_critique_reasoning",
        "groove_pocket",
        "transformation_originality",
        "mix_artifact_audit",
        "arrangement_energy_arc",
        "weak_section_start_sec",
        "dj_playability",
        "hard_red_flags",
        "harsh_verdict",
        "mutations",
    ],
}


def clamp_score(value: float | int | str | None, default: float = 5.0) -> float:
    """Clamp an axis score cleanly into [0.0, 10.0]."""
    if value is None:
        return round(default, 2)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return round(default, 2)
    if not math.isfinite(parsed):
        return round(default, 2)
    return round(max(0.0, min(10.0, parsed)), 2)


def clamp_remix_strength(value: float | int | str | None, default: float = 0.68) -> float:
    """Clamp critic mutation `remix_strength` strictly to [0.25, 0.92]."""
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return round(max(MIN_MUTATION_REMIX_STRENGTH, min(MAX_MUTATION_REMIX_STRENGTH, parsed)), 3)


def _normalize_optional_sec(raw: Any) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return round(val, 2)


def _normalize_mrt3_role(raw: Any) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned or cleaned in ("none", "null"):
        return None
    return cleaned if cleaned in ALLOWED_MRT3_ROLES else None


@dataclass(frozen=True)
class AudioboxAestheticsScores:
    """Deterministic Meta Audiobox Aesthetics (`CE`, `CU`, `PC`, `PQ`, CC-BY 4.0) metrics."""

    ce: float  # Content Enjoyment (1.0 - 10.0)
    cu: float  # Content Usefulness (1.0 - 10.0)
    pc: float  # Production Complexity (1.0 - 10.0)
    pq: float  # Production Quality (1.0 - 10.0)
    source: str = "deterministic_offline_surrogate"
    license: str = AUDIOBOX_AESTHETICS_LICENSE

    @property
    def mean_score(self) -> float:
        return round((self.ce + self.cu + self.pc + self.pq) / 4.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "CE": round(self.ce, 2),
            "CU": round(self.cu, 2),
            "PC": round(self.pc, 2),
            "PQ": round(self.pq, 2),
            "mean": self.mean_score,
            "source": self.source,
            "license": self.license,
        }


def compute_audiobox_aesthetics(
    audio_path: Path,
    *,
    dsp_report: DSPAnalysisReport | None = None,
    dsp_audit: Mapping[str, Any] | None = None,
    predictor: Callable[[Path], Mapping[str, float]] | None = None,
) -> AudioboxAestheticsScores:
    """Compute Audiobox Aesthetics (`CE`, `CU`, `PC`, `PQ`, CC-BY 4.0) or offline surrogate."""
    if predictor is not None:
        raw = predictor(audio_path)
        return AudioboxAestheticsScores(
            ce=clamp_score(raw.get("CE", raw.get("ce")), default=7.0),
            cu=clamp_score(raw.get("CU", raw.get("cu")), default=7.0),
            pc=clamp_score(raw.get("PC", raw.get("pc")), default=7.0),
            pq=clamp_score(raw.get("PQ", raw.get("pq")), default=7.0),
            source="audiobox_aesthetics_injected",
            license=AUDIOBOX_AESTHETICS_LICENSE,
        )

    # Optional real `audiobox_aesthetics` runtime on Modal/CPU when installed
    try:
        ab_mod: Any = importlib.import_module("audiobox_aesthetics.infer")
        init_fn: Any = getattr(ab_mod, "initialize_predictor", None)
        if callable(init_fn):
            pred = init_fn()
            out = pred.forward([{"path": str(audio_path)}])
            if isinstance(out, list) and out and isinstance(out[0], Mapping):
                row = out[0]
                return AudioboxAestheticsScores(
                    ce=clamp_score(row.get("CE"), default=7.0),
                    cu=clamp_score(row.get("CU"), default=7.0),
                    pc=clamp_score(row.get("PC"), default=7.0),
                    pq=clamp_score(row.get("PQ"), default=7.0),
                    source="audiobox_aesthetics_neural",
                    license=AUDIOBOX_AESTHETICS_LICENSE,
                )
    except Exception:
        pass

    report = dsp_report if dsp_report is not None else analyze_track(audio_path)
    audit = (
        dict(dsp_audit) if dsp_audit is not None else _analyze_arrangement_and_artifacts(audio_path)
    )

    contrast_db = float(audit.get("energy_contrast_db", 3.5))
    metallic = float(audit.get("metallic_harshness_ratio", 0.05))
    sub_corr = float(report.sub_mono_correlation_120hz)
    crest = float(report.crest_factor_db)
    tp = float(report.true_peak_dbtp)
    lufs_err = abs(float(report.integrated_lufs) - (-8.6))

    ce = clamp_score(6.6 + min(2.4, contrast_db * 0.45) - metallic * 4.0)
    cu = clamp_score(6.8 + (1.8 if tp <= -1.0 else -1.5) - 0.25 * lufs_err + sub_corr * 0.9)
    pc = clamp_score(6.4 + min(2.2, max(0.0, (crest - 4.5) * 0.35)) + min(1.0, contrast_db * 0.15))
    pq = clamp_score(5.6 + sub_corr * 2.5 + (1.4 if tp <= -1.0 else -1.2) - metallic * 6.0)
    return AudioboxAestheticsScores(
        ce=ce,
        cu=cu,
        pc=pc,
        pq=pq,
        source="deterministic_offline_surrogate",
        license=AUDIOBOX_AESTHETICS_LICENSE,
    )


@dataclass(frozen=True)
class CriticMutations:
    """Structured parameter mutations emitted for the next autopilot attempt."""

    pre_clean_vocals: bool = False
    remix_strength: float = 0.68
    retake_at_sec: float | None = None
    retake_end_sec: float | None = None
    chain_mrt3_role: str | None = None
    prompt_addendum: str = ""

    def to_dict(self) -> dict[str, Any]:
        start = _normalize_optional_sec(self.retake_at_sec)
        end = _normalize_optional_sec(self.retake_end_sec)
        valid_end = end if (start is not None and end is not None and end > start) else None
        return {
            "pre_clean_vocals": bool(self.pre_clean_vocals),
            "remix_strength": clamp_remix_strength(self.remix_strength),
            "retake_at_sec": start,
            "retake_end_sec": valid_end,
            "chain_mrt3_role": _normalize_mrt3_role(self.chain_mrt3_role),
            "prompt_addendum": self.prompt_addendum.strip(),
        }


@dataclass(frozen=True)
class AdversarialCritique:
    """Complete 5-axis harsh critic report with MuseCritic notes, Audiobox & CLAP2-L fusion."""

    groove_pocket: float
    transformation_originality: float
    mix_artifact_audit: float
    arrangement_energy_arc: float
    dj_playability: float
    overall_score: float
    pass_threshold: float
    passed: bool
    hard_red_flags: tuple[str, ...]
    harsh_verdict: str
    mutations: CriticMutations
    weak_section_start_sec: float | None = None
    weak_section_end_sec: float | None = None
    scorer_source: str = "deterministic_offline_dsp"
    model_used: str = ""
    muse_critique_reasoning: dict[str, str] = field(default_factory=dict)
    audiobox_aesthetics: AudioboxAestheticsScores | None = None
    clap2_metrics: CLAP2Metrics | None = None
    taste_affinity_score: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "muse_critique_reasoning": dict(self.muse_critique_reasoning),
            "groove_pocket": round(self.groove_pocket, 2),
            "transformation_originality": round(self.transformation_originality, 2),
            "mix_artifact_audit": round(self.mix_artifact_audit, 2),
            "arrangement_energy_arc": round(self.arrangement_energy_arc, 2),
            "weak_section_start_sec": self.weak_section_start_sec,
            "weak_section_end_sec": self.weak_section_end_sec,
            "dj_playability": round(self.dj_playability, 2),
            "overall_score": round(self.overall_score, 2),
            "pass_threshold": round(self.pass_threshold, 2),
            "passed": bool(self.passed),
            "hard_red_flags": list(self.hard_red_flags),
            "harsh_verdict": self.harsh_verdict,
            "mutations": self.mutations.to_dict(),
            "audiobox_aesthetics": (
                self.audiobox_aesthetics.to_dict() if self.audiobox_aesthetics is not None else None
            ),
            "clap2_metrics": (
                self.clap2_metrics.to_dict() if self.clap2_metrics is not None else None
            ),
            "taste_affinity_score": (
                round(float(self.taste_affinity_score), 4)
                if self.taste_affinity_score is not None
                else None
            ),
            "scorer_source": self.scorer_source,
            "model_used": self.model_used,
            "diagnostics": dict(self.diagnostics),
        }


def _apply_taste_affinity_calibration(
    overall: float,
    taste_affinity_score: float | None,
) -> tuple[float, float]:
    """Apply bounded [-0.4, +0.4] producer acoustic taste calibration nudge to overall score."""
    if taste_affinity_score is None or not math.isfinite(float(taste_affinity_score)):
        return round(overall, 2), 0.0
    clamped_affinity = max(0.0, min(1.0, float(taste_affinity_score)))
    nudge = max(-0.4, min(0.4, (clamped_affinity - 0.5) * 0.8))
    return clamp_score(overall + nudge, default=overall), round(nudge, 3)


def compute_weighted_overall_score(
    *,
    groove_pocket: float,
    transformation_originality: float,
    mix_artifact_audit: float,
    arrangement_energy_arc: float,
    dj_playability: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Compute weighted overall score on 0.0-10.0 scale."""
    w = dict(
        weights
        or {
            "groove_pocket": 0.25,
            "transformation_originality": 0.25,
            "mix_artifact_audit": 0.20,
            "arrangement_energy_arc": 0.15,
            "dj_playability": 0.15,
        }
    )
    total_w = sum(max(0.0, float(v)) for v in w.values()) or 1.0
    score = (
        max(0.0, float(w.get("groove_pocket", 0.25))) * groove_pocket
        + max(0.0, float(w.get("transformation_originality", 0.25))) * transformation_originality
        + max(0.0, float(w.get("mix_artifact_audit", 0.20))) * mix_artifact_audit
        + max(0.0, float(w.get("arrangement_energy_arc", 0.15))) * arrangement_energy_arc
        + max(0.0, float(w.get("dj_playability", 0.15))) * dj_playability
    ) / total_w
    return clamp_score(score)


def _analyze_arrangement_and_artifacts(audio_path: Path) -> dict[str, Any]:
    """Deterministic DSP audit for weak sections, late repetition, harshness, and vocal bleed."""
    stereo, sr = load_stereo_audio(audio_path)
    mono = to_mono(stereo)
    duration_sec = float(mono.size) / float(max(sr, 1))

    if mono.size < max(sr // 2, 256):
        return {
            "duration_sec": round(duration_sec, 2),
            "weak_section_start_sec": None,
            "weak_section_end_sec": None,
            "late_repetition_window_sec": None,
            "late_track_repetition_score": 0.0,
            "energy_contrast_db": 0.0,
            "metallic_harshness_ratio": 0.0,
            "center_vocal_energy_ratio": 0.0,
        }

    win_sec = 4.0 if duration_sec < 32.0 else 8.0
    win_samples = max(256, int(win_sec * sr))
    rms_vals: list[tuple[float, float]] = []
    for start_idx in range(0, mono.size, win_samples):
        seg = mono[start_idx : start_idx + win_samples]
        if seg.size < win_samples // 4:
            continue
        rms = float(np.sqrt(np.mean(seg**2)) + 1e-9)
        rms_vals.append((round(start_idx / float(sr), 2), rms))

    weak_section_end_sec: float | None = None
    if len(rms_vals) >= 3:
        rms_only = [r for _, r in rms_vals]
        max_rms = max(rms_only)
        min_rms = min(rms_only)
        energy_contrast_db = round(20.0 * math.log10(max(max_rms, 1e-9) / max(min_rms, 1e-9)), 2)
        interior = rms_vals[1:-1] if len(rms_vals) > 2 else rms_vals
        weak_ts, weak_rms = min(interior, key=lambda pair: pair[1])
        weak_section_start_sec: float | None = weak_ts if weak_rms < max_rms * 0.78 else None
        if weak_section_start_sec is not None:
            cand_end = round(min(duration_sec, weak_section_start_sec + max(8.0, win_sec * 2.0)), 2)
            weak_section_end_sec = cand_end if cand_end > weak_section_start_sec else None
    else:
        energy_contrast_db = 3.0
        weak_section_start_sec = None

    # Deterministic late-track vocal-band (300-3400 Hz) monotony detector for tracks >= 60s
    # Diagnostic telemetry only — never emits false-positive hard red flags on clean grooves.
    late_repetition_window_sec: list[float] | None = None
    late_track_repetition_score = 0.0
    if duration_sec >= 60.0 and sr >= 8000:
        half_start = int(0.50 * mono.size)
        half_end = int(0.95 * mono.size)
        rep_win = max(256, int(4.0 * sr))
        band_vecs: list[tuple[float, np.ndarray]] = []
        rep_freqs = np.fft.rfftfreq(rep_win, d=1.0 / float(sr))
        rep_vocal_mask = (rep_freqs >= 300.0) & (rep_freqs <= 3400.0)
        if np.any(rep_vocal_mask):
            rep_hann = np.hanning(rep_win)
            v_indices = np.flatnonzero(rep_vocal_mask)
            bin_edges = np.linspace(0, v_indices.size, 25, dtype=int)
            for idx in range(half_start, max(half_start, half_end - rep_win + 1), rep_win):
                seg = mono[idx : idx + rep_win]
                if seg.size < rep_win:
                    continue
                seg_rms = float(np.sqrt(np.mean(seg**2)))
                if seg_rms < 1e-4:
                    band_vecs.append((idx / float(sr), np.zeros(24, dtype=np.float64)))
                    continue
                mag = np.abs(np.fft.rfft(seg * rep_hann))[v_indices]
                env = np.array(
                    [
                        float(np.mean(mag[bin_edges[b] : max(bin_edges[b] + 1, bin_edges[b + 1])]))
                        for b in range(24)
                    ],
                    dtype=np.float64,
                )
                norm = float(np.linalg.norm(env))
                if norm > 1e-12:
                    env = env / norm
                band_vecs.append((idx / float(sr), env))

            best_run_len = 0
            best_run_start = 0.0
            best_run_end = 0.0
            best_run_sim = 0.0
            cur_run_len = 0
            cur_start = 0.0
            cur_sims: list[float] = []
            for i in range(len(band_vecs) - 1):
                t0, v0 = band_vecs[i]
                t1, v1 = band_vecs[i + 1]
                n0 = float(np.linalg.norm(v0))
                n1 = float(np.linalg.norm(v1))
                sim = float(np.dot(v0, v1)) if (n0 > 0.5 and n1 > 0.5) else 0.0
                if sim >= 0.985:
                    if cur_run_len == 0:
                        cur_start = t0
                        cur_sims = []
                    cur_run_len += 1
                    cur_sims.append(sim)
                    cur_end = t1 + 4.0
                    mean_sim = sum(cur_sims) / float(len(cur_sims))
                    if cur_run_len > best_run_len or (
                        cur_run_len == best_run_len and mean_sim > best_run_sim
                    ):
                        best_run_len = cur_run_len
                        best_run_start = cur_start
                        best_run_end = min(duration_sec, cur_end)
                        best_run_sim = mean_sim
                else:
                    cur_run_len = 0
                    cur_sims = []

            if best_run_len >= 3:
                late_repetition_window_sec = [round(best_run_start, 2), round(best_run_end, 2)]
                late_track_repetition_score = round(best_run_sim, 4)

    max_fft = min(mono.size, sr * 12)
    start = max(0, (mono.size - max_fft) // 2)
    seg_stereo = stereo[start : start + max_fft]
    mid = 0.5 * (seg_stereo[:, 0] + seg_stereo[:, 1])
    side = 0.5 * (seg_stereo[:, 0] - seg_stereo[:, 1])
    win = np.hanning(mid.size)
    mid_spec = np.abs(np.fft.rfft(mid * win))
    side_spec = np.abs(np.fft.rfft(side * win))
    freqs = np.fft.rfftfreq(mid.size, d=1.0 / float(sr))

    total_e = float(np.sum(mid_spec**2)) + 1e-12
    high_mask = freqs >= 6500.0
    metallic_ratio = float(np.sum(mid_spec[high_mask] ** 2) / total_e) if np.any(high_mask) else 0.0

    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    if np.any(vocal_mask):
        vocal_mid_e = float(np.sum(mid_spec[vocal_mask] ** 2))
        vocal_side_e = float(np.sum(side_spec[vocal_mask] ** 2))
        center_vocal_ratio = vocal_mid_e / (vocal_mid_e + vocal_side_e + 1e-12)
    else:
        center_vocal_ratio = 0.5

    from packages.mcp_dsp_analyzer import audit_audio_integrity
    from packages.orchestrator.reward_engine import (
        compute_kurt6k_crackle,
        compute_lowpass_dullness_score,
    )

    kurt6k = compute_kurt6k_crackle(stereo, sr)
    hf_air_ratio, lowpass_dullness_penalty = compute_lowpass_dullness_score(stereo, sr)
    integrity = audit_audio_integrity(audio_path)

    return {
        "duration_sec": round(duration_sec, 2),
        "weak_section_start_sec": weak_section_start_sec,
        "weak_section_end_sec": weak_section_end_sec,
        "late_repetition_window_sec": late_repetition_window_sec,
        "late_track_repetition_score": late_track_repetition_score,
        "energy_contrast_db": energy_contrast_db,
        "metallic_harshness_ratio": round(metallic_ratio, 4),
        "center_vocal_energy_ratio": round(center_vocal_ratio, 4),
        "kurt6k": kurt6k,
        "hf_air_ratio": hf_air_ratio,
        "lowpass_dullness_penalty": lowpass_dullness_penalty,
        "audio_integrity_passed": integrity.passed,
        "audio_integrity_static": integrity.is_static_or_noise,
        "audio_integrity_failures": list(integrity.failure_reasons),
    }


@dataclass(frozen=True)
class AITellAuditResult:
    """Forensic DSP audit measuring AI-tell acoustics and vocal-vs-instrumental rubric mode."""

    hf_shimmer_index: float
    low_mid_mud_ratio: float
    transient_punch_score: float
    stereo_phase_balance: float
    has_vocals_detected: bool
    vocal_presence_ratio: float
    rubric_mode: str
    human_authenticity_score: float
    ai_tell_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hf_shimmer_index": round(self.hf_shimmer_index, 4),
            "low_mid_mud_ratio": round(self.low_mid_mud_ratio, 4),
            "transient_punch_score": round(self.transient_punch_score, 2),
            "stereo_phase_balance": round(self.stereo_phase_balance, 4),
            "has_vocals_detected": bool(self.has_vocals_detected),
            "vocal_presence_ratio": round(self.vocal_presence_ratio, 4),
            "rubric_mode": self.rubric_mode,
            "human_authenticity_score": round(self.human_authenticity_score, 2),
            "ai_tell_flags": list(self.ai_tell_flags),
        }


def compute_ai_tell_audit(
    audio_path: Path,
    *,
    dsp_report: DSPAnalysisReport | None = None,
    vocal_hint: bool | None = None,
) -> AITellAuditResult:
    """Compute deterministic AI-tell metrics (6-14 kHz shimmer, mud, transient punch, vocal split).

    Separates `instrumental_club` vs `vocal_club` rubrics (inspired by GroovaScore's
    disentangled rubric methodology with zero non-commercial weights).
    """
    from packages.club_midside_master.club_finisher import measure_hf_shimmer_and_mud
    from packages.mcp_dsp_analyzer import audit_audio_integrity

    integrity = audit_audio_integrity(audio_path)
    stereo, sr = load_stereo_audio(audio_path)
    mono = to_mono(stereo)
    report = dsp_report if dsp_report is not None else analyze_track(audio_path)
    shimmer_idx, mud_ratio = measure_hf_shimmer_and_mud(stereo, sr)

    # 1. Transient punch score (0-10) via 10 ms short-time RMS 95th/50th ratio + crest factor
    frame_len = max(64, round(0.010 * float(max(sr, 1))))
    n_frames = mono.size // frame_len
    if n_frames >= 4:
        framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(framed), axis=1)) + 1e-9
        p95 = float(np.percentile(frame_rms, 95))
        p50 = float(np.percentile(frame_rms, 50))
        onset_ratio = p95 / max(p50, 1e-9)
        transient_punch = clamp_score(
            3.0
            + min(4.8, (onset_ratio - 1.0) * 2.4)
            + min(2.2, max(0.0, report.crest_factor_db - 4.5) * 0.45)
        )
    else:
        transient_punch = clamp_score(5.5)

    # 2. Stereo phase balance (0-1)
    if stereo.shape[0] >= 64:
        l_norm = float(np.linalg.norm(stereo[:, 0]))
        r_norm = float(np.linalg.norm(stereo[:, 1]))
        if l_norm > 1e-9 and r_norm > 1e-9:
            corr = float(np.dot(stereo[:, 0], stereo[:, 1]) / (l_norm * r_norm))
            stereo_balance = round(max(0.0, min(1.0, 0.5 * (corr + 1.0))), 4)
        else:
            stereo_balance = 1.0
    else:
        stereo_balance = 1.0

    # 3. Vocal presence ratio (center harmonic mid energy in 300-3400 Hz vs full spectrum)
    max_fft = min(mono.size, int(max(sr, 1)) * 12)
    if max_fft >= 128:
        start = max(0, (mono.size - max_fft) // 2)
        seg_st = stereo[start : start + max_fft]
        mid = 0.5 * (seg_st[:, 0] + seg_st[:, 1])
        side = 0.5 * (seg_st[:, 0] - seg_st[:, 1])
        win = np.hanning(mid.size)
        mid_psd = np.square(np.abs(np.fft.rfft(mid * win)))
        side_psd = np.square(np.abs(np.fft.rfft(side * win)))
        freqs = np.fft.rfftfreq(mid.size, d=1.0 / float(max(sr, 1)))
        total_e = float(np.sum(mid_psd) + np.sum(side_psd)) + 1e-18
        v_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        if np.any(v_mask):
            v_mid = float(np.sum(mid_psd[v_mask]))
            v_side = float(np.sum(side_psd[v_mask]))
            center_focus = v_mid / (v_mid + v_side + 1e-18)
            v_share = v_mid / total_e
            # Require both strong 300-3400 Hz share AND center-panned focus
            vocal_presence_ratio = round(max(0.0, min(1.0, v_share * center_focus)), 4)
        else:
            vocal_presence_ratio = 0.0
    else:
        vocal_presence_ratio = 0.0

    has_vocals = bool(vocal_hint) if vocal_hint is not None else (vocal_presence_ratio >= 0.42)
    rubric_mode = "vocal_club" if has_vocals else "instrumental_club"

    ai_flags: list[str] = []
    if shimmer_idx > 0.30:
        ai_flags.append("diffusion_hf_shimmer")
    if mud_ratio > 0.44:
        ai_flags.append("low_mid_mud")
    if transient_punch < 4.5:
        ai_flags.append("smeared_transients")

    authenticity = clamp_score(
        8.8
        - max(0.0, shimmer_idx - 0.30) * 6.5
        - max(0.0, mud_ratio - 0.25) * 4.5
        - max(0.0, 6.5 - transient_punch) * 0.45
        + (0.4 if report.sub_mono_correlation_120hz >= 0.90 else -0.6)
    )
    if not integrity.passed:
        if integrity.is_static_or_noise and "static_or_white_noise" not in ai_flags:
            ai_flags.append("static_or_white_noise")
        for reason in integrity.failure_reasons:
            if reason not in ai_flags:
                ai_flags.append(reason)
        authenticity = min(authenticity, 1.0)
    return AITellAuditResult(
        hf_shimmer_index=shimmer_idx,
        low_mid_mud_ratio=mud_ratio,
        transient_punch_score=transient_punch,
        stereo_phase_balance=stereo_balance,
        has_vocals_detected=has_vocals,
        vocal_presence_ratio=vocal_presence_ratio,
        rubric_mode=rubric_mode,
        human_authenticity_score=authenticity,
        ai_tell_flags=tuple(ai_flags),
    )


def _collect_deterministic_red_flags(
    *,
    dsp_report: DSPAnalysisReport,
    clap2_anchor_sim: float | None,
    dsp_audit: Mapping[str, Any],
    profile: ProducerTasteProfile,
    existing_flags: list[str] | None = None,
    rubric_mode: str = "vocal_club",
    is_lossy_dsp_source: bool = False,
    groove_diagnostic: GrooveDiagnosticReport | None = None,
    is_self_sculpt_polish: bool = False,
) -> list[str]:
    flags = list(dict.fromkeys(str(f).strip() for f in (existing_flags or []) if str(f).strip()))
    if rubric_mode == "instrumental_club":
        flags = [f for f in flags if f != "vocal_bleed"]
    if is_self_sculpt_polish:
        flags = [f for f in flags if f != "timid_remix"]
    if dsp_audit.get("audio_integrity_passed") is False:
        if dsp_audit.get("audio_integrity_static") and "static_or_white_noise" not in flags:
            flags.append("static_or_white_noise")
        if "audio_integrity_failed" not in flags:
            flags.append("audio_integrity_failed")
    if (
        not is_self_sculpt_polish
        and clap2_anchor_sim is not None
        and clap2_anchor_sim > profile.timid_remix_clap2_threshold
        and "timid_remix" not in flags
    ):
        flags.append("timid_remix")
    if dsp_report.sub_mono_correlation_120hz < 0.85 and "sub_phase_collapse" not in flags:
        flags.append("sub_phase_collapse")
    tp_limit = LOSSY_TRUE_PEAK_RED_FLAG_DBTP if is_lossy_dsp_source else -0.95
    if (
        dsp_report.true_peak_dbtp > tp_limit or dsp_report.crest_factor_db < 5.5
    ) and "clipping_or_squashed" not in flags:
        flags.append("clipping_or_squashed")
    if float(dsp_audit.get("metallic_harshness_ratio", 0.0)) > 0.42 and (
        "metallic_artifacts" not in flags
    ):
        flags.append("metallic_artifacts")
    if float(dsp_audit.get("kurt6k", 0.0)) > 180.0 and "hf_impulsive_crackle_kurt6k" not in flags:
        flags.append("hf_impulsive_crackle_kurt6k")
    if (
        groove_diagnostic is not None
        and any(g.symptom == "mid_track_genre_whiplash" for g in groove_diagnostic.diagnosed_gaps)
        and "mid_track_genre_whiplash" not in flags
    ):
        flags.append("mid_track_genre_whiplash")
    if (
        groove_diagnostic is not None
        and any(g.symptom == "halftime_dubstep_drift" for g in groove_diagnostic.diagnosed_gaps)
        and "dubstep_or_broken_2step_drift" not in flags
    ):
        flags.append("dubstep_or_broken_2step_drift")
    return flags


def _derive_mutations_from_scores(
    *,
    current_remix_strength: float,
    groove_pocket: float,
    transformation_originality: float,
    mix_artifact_audit: float,
    arrangement_energy_arc: float,
    weak_section_start_sec: float | None,
    hard_red_flags: list[str],
    target_genre: str,
    weak_section_end_sec: float | None = None,
    duration_sec: float | None = None,
) -> CriticMutations:
    pre_clean = "vocal_bleed" in hard_red_flags or mix_artifact_audit < 7.0
    next_strength = float(current_remix_strength)
    addendum_parts: list[str] = []

    if "timid_remix" in hard_red_flags or transformation_originality < 7.8:
        next_strength = clamp_remix_strength(current_remix_strength + 0.14)
        addendum_parts.append(
            f"Push bolder {target_genre.replace('_', ' ')} re-synthesis transformation with fresh "
            "drum groove and bassline variation."
        )
    elif "metallic_artifacts" in hard_red_flags or mix_artifact_audit < 7.2:
        next_strength = clamp_remix_strength(current_remix_strength - 0.10)
        addendum_parts.append(
            "Reduce upper-mid ringing and harsh neural shimmer; keep transients dry and analog."
        )
    else:
        next_strength = clamp_remix_strength(current_remix_strength)

    if pre_clean:
        addendum_parts.append("Strip residual vocal ghosting via BS-RoFormer dereverb pre-clean.")

    retake_sec = (
        weak_section_start_sec
        if (arrangement_energy_arc < 8.0 and weak_section_start_sec is not None)
        else None
    )
    retake_end: float | None = None
    if retake_sec is not None:
        if weak_section_end_sec is not None and weak_section_end_sec > retake_sec + 1.0:
            retake_end = round(weak_section_end_sec, 2)
        else:
            cand_end = retake_sec + 16.0
            if duration_sec is not None and duration_sec > retake_sec + 2.0:
                cand_end = min(cand_end, duration_sec - 1.0)
            if cand_end > retake_sec + 1.0:
                retake_end = round(cand_end, 2)
        if retake_end is not None:
            addendum_parts.append(
                f"Surgically replace weak section {retake_sec:g}s-{retake_end:g}s cleanly."
            )
        else:
            addendum_parts.append(
                f"Rebuild energy drop/transition cleanly from {retake_sec:g}s onward."
            )

    mrt3_role: str | None = None
    if groove_pocket < 7.8:
        mrt3_role = "percussion" if "uk" in target_genre or "garage" in target_genre else "bass"
        addendum_parts.append(f"Reinforce groove pocket with tight {mrt3_role} rhythmic layer.")
    elif "sub_phase_collapse" in hard_red_flags:
        mrt3_role = "bass"
        addendum_parts.append("Lock sub-bass strictly mono below 120 Hz.")

    return CriticMutations(
        pre_clean_vocals=pre_clean,
        remix_strength=next_strength,
        retake_at_sec=retake_sec,
        retake_end_sec=retake_end,
        chain_mrt3_role=mrt3_role,
        prompt_addendum=" ".join(addendum_parts).strip(),
    )


def _evaluate_deterministic_offline(
    candidate_audio_path: Path,
    *,
    dsp_report: DSPAnalysisReport,
    target_genre: str,
    clap2_metrics: CLAP2Metrics,
    audiobox: AudioboxAestheticsScores,
    dsp_audit: Mapping[str, Any],
    current_remix_strength: float,
    profile: ProducerTasteProfile,
    pass_threshold: float,
    taste_affinity_score: float | None = None,
    ai_tell_audit: AITellAuditResult | None = None,
    groove_diagnostic: GrooveDiagnosticReport | None = None,
    is_lossy_dsp_source: bool = False,
    dsp_source: str | None = None,
    fallback_note: str | None = None,
    is_self_sculpt_polish: bool = False,
) -> AdversarialCritique:
    """Deterministic offline DSP + Audiobox + CLAP2-L MuseCritic scorer (zero external calls)."""
    bpm_win = profile.bpm_window_for(target_genre)
    clap2_anchor_sim = None if is_self_sculpt_polish else clap2_metrics.anchor_sim
    ai_tell = (
        ai_tell_audit
        if ai_tell_audit is not None
        else compute_ai_tell_audit(candidate_audio_path, dsp_report=dsp_report)
    )

    # MuseCritic reasoning generated BEFORE final axis scoring
    muse_reasoning = {
        "groove_notes": (
            f"Measured {dsp_report.bpm:.1f} BPM (target {bpm_win.min_bpm:.0f}-"
            f"{bpm_win.max_bpm:.0f}), swing {dsp_report.swing_ratio_pct:.1f}%, "
            f"crest {dsp_report.crest_factor_db:.1f} dB, "
            f"punch {ai_tell.transient_punch_score:.1f}, "
            f"Audiobox PC={audiobox.pc:.1f}."
        ),
        "originality_notes": (
            f"CLAP2-L anchor_sim={clap2_anchor_sim} (timid limit "
            f"{profile.timid_remix_clap2_threshold:.2f}), text_sim={clap2_metrics.text_sim}, "
            f"Audiobox CE={audiobox.ce:.1f}."
        ),
        "artifact_notes": (
            f"Rubric={ai_tell.rubric_mode}, "
            f"sub mono corr={dsp_report.sub_mono_correlation_120hz:.3f}, "
            f"true peak={dsp_report.true_peak_dbtp:.2f} dBTP, "
            f"6-14kHz shimmer={ai_tell.hf_shimmer_index:.3f}, "
            f"low-mid mud={ai_tell.low_mid_mud_ratio:.3f}, "
            f"Audiobox PQ={audiobox.pq:.1f}."
        ),
        "arrangement_notes": (
            f"Energy contrast={float(dsp_audit.get('energy_contrast_db', 0.0)):.1f} dB, "
            f"weak_section_start_sec={dsp_audit.get('weak_section_start_sec')}."
        ),
        "dj_playability_notes": (
            f"Integrated loudness={dsp_report.integrated_lufs:.1f} LUFS, "
            f"human authenticity={ai_tell.human_authenticity_score:.1f}/10, "
            f"Audiobox CU={audiobox.cu:.1f}."
        ),
    }

    if bpm_win.min_bpm <= dsp_report.bpm <= bpm_win.max_bpm:
        bpm_pts = 4.6
    else:
        bpm_dist = min(
            abs(dsp_report.bpm - bpm_win.min_bpm),
            abs(dsp_report.bpm - bpm_win.max_bpm),
        )
        bpm_pts = max(1.0, 4.6 - 0.18 * bpm_dist)
    swing_err = abs(dsp_report.swing_ratio_pct - bpm_win.target_swing_pct)
    swing_pts = max(1.2, 3.0 - 0.08 * swing_err)
    crest_pts = (
        2.4 if dsp_report.crest_factor_db >= 7.0 else max(0.5, dsp_report.crest_factor_db / 3.0)
    )
    groove_pocket = clamp_score(0.80 * (bpm_pts + swing_pts + crest_pts) + 0.20 * audiobox.pc)

    if clap2_anchor_sim is None:
        orig_score = 7.4 + min(1.8, max(0.0, (current_remix_strength - 0.45) * 3.5))
    elif clap2_anchor_sim > profile.timid_remix_clap2_threshold:
        excess = clap2_anchor_sim - profile.timid_remix_clap2_threshold
        orig_score = max(2.5, 5.4 - excess * 35.0)
    elif clap2_anchor_sim < 0.55:
        orig_score = 6.8
    else:
        sweet_dist = abs(clap2_anchor_sim - 0.82)
        orig_score = max(6.8, 9.5 - sweet_dist * 10.0)
    transformation_originality = clamp_score(0.80 * orig_score + 0.20 * audiobox.ce)

    metallic_ratio = float(dsp_audit.get("metallic_harshness_ratio", 0.0))
    sub_pts = (
        3.5
        if dsp_report.sub_mono_correlation_120hz >= 0.92
        else max(0.5, 3.5 * dsp_report.sub_mono_correlation_120hz)
    )
    tp_pts = (
        2.5
        if dsp_report.true_peak_dbtp <= -1.0
        else max(0.0, 2.5 - (dsp_report.true_peak_dbtp + 1.0) * 3.0)
    )
    clean_hf_pts = max(0.5, 4.0 - metallic_ratio * 8.5)
    mix_artifact_audit = clamp_score(0.75 * (sub_pts + tp_pts + clean_hf_pts) + 0.25 * audiobox.pq)

    contrast_db = float(dsp_audit.get("energy_contrast_db", 3.0))
    weak_sec = _normalize_optional_sec(dsp_audit.get("weak_section_start_sec"))
    weak_end = _normalize_optional_sec(dsp_audit.get("weak_section_end_sec"))
    if weak_sec is None or (weak_end is not None and weak_end <= weak_sec):
        weak_end = None
    dur_val = float(dsp_audit.get("duration_sec", 0.0))
    dur_opt = dur_val if dur_val > 0.0 else None
    arc_base = 8.9 if contrast_db >= 4.0 else (7.6 + contrast_db * 0.3)
    if weak_sec is not None:
        arc_base -= 0.7
    arrangement_energy_arc = clamp_score(0.85 * arc_base + 0.15 * audiobox.ce)

    lufs_err = abs(dsp_report.integrated_lufs - (-8.6))
    lufs_pts = max(1.0, 3.5 - 0.35 * lufs_err)
    dj_sub_pts = 3.5 if dsp_report.sub_mono_correlation_120hz >= 0.90 else 1.8
    dj_headroom_pts = 3.0 if dsp_report.true_peak_dbtp <= -1.0 else 1.0
    dj_playability = clamp_score(
        0.75 * (lufs_pts + dj_sub_pts + dj_headroom_pts) + 0.25 * audiobox.cu
    )

    hard_red_flags = _collect_deterministic_red_flags(
        dsp_report=dsp_report,
        clap2_anchor_sim=clap2_anchor_sim,
        dsp_audit=dsp_audit,
        profile=profile,
        rubric_mode=ai_tell.rubric_mode,
        is_lossy_dsp_source=is_lossy_dsp_source,
        groove_diagnostic=groove_diagnostic,
        is_self_sculpt_polish=is_self_sculpt_polish,
    )

    # Disentangle vocal vs instrumental rubric weights (instrumentals weight groove & clean mix)
    effective_weights = dict(profile.axis_weights)
    if ai_tell.rubric_mode == "instrumental_club":
        effective_weights = {
            "groove_pocket": 0.28,
            "transformation_originality": 0.22,
            "mix_artifact_audit": 0.22,
            "arrangement_energy_arc": 0.13,
            "dj_playability": 0.15,
        }

    raw_overall = compute_weighted_overall_score(
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        dj_playability=dj_playability,
        weights=effective_weights,
    )
    overall, affinity_nudge = _apply_taste_affinity_calibration(raw_overall, taste_affinity_score)
    passed = overall >= pass_threshold and len(hard_red_flags) == 0

    mutations = _derive_mutations_from_scores(
        current_remix_strength=current_remix_strength,
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        weak_section_start_sec=weak_sec,
        weak_section_end_sec=weak_end,
        duration_sec=dur_opt,
        hard_red_flags=hard_red_flags,
        target_genre=target_genre,
    )

    if passed:
        genre_label = target_genre.replace("_", " ")
        verdict = (
            f"PASS ({overall:.2f}/{pass_threshold:.1f}): Club-ready {genre_label} "
            f"pocket ({dsp_report.bpm:.1f} BPM, sub mono "
            f"{dsp_report.sub_mono_correlation_120hz:.2f}, "
            f"{dsp_report.integrated_lufs:.1f} LUFS, PQ={audiobox.pq:.1f}) "
            "with zero hard red flags."
        )
    else:
        flag_str = ", ".join(hard_red_flags) if hard_red_flags else "score below threshold"
        verdict = (
            f"KILL ({overall:.2f}/{pass_threshold:.1f}): Rejected due to [{flag_str}]. "
            f"Next attempt mutates remix_strength={mutations.remix_strength:g}"
            + (f", retake_at_sec={mutations.retake_at_sec:g}" if mutations.retake_at_sec else "")
            + (" with pre_clean_vocals=True." if mutations.pre_clean_vocals else ".")
        )

    diagnostics: dict[str, Any] = {
        **dsp_audit,
        "dsp_source": (
            dsp_source
            if dsp_source is not None
            else ("lossy_preview_audio" if is_lossy_dsp_source else "lossless_audio_file")
        ),
        "rubric_mode": ai_tell.rubric_mode,
        "ai_tell_audit": ai_tell.to_dict(),
        "clap2_anchor_sim": clap2_anchor_sim,
        "clap2_text_sim": clap2_metrics.text_sim,
        "tunejury_preference_score": clap2_metrics.tunejury_preference_score,
        "audiobox_mean": audiobox.mean_score,
        "dsp_bpm": dsp_report.bpm,
        "dsp_lufs": dsp_report.integrated_lufs,
        "dsp_true_peak_dbtp": dsp_report.true_peak_dbtp,
        "dsp_crest_factor_db": dsp_report.crest_factor_db,
        "dsp_sub_mono_120hz": dsp_report.sub_mono_correlation_120hz,
    }
    if groove_diagnostic is not None:
        diagnostics["groove_diagnostic"] = groove_diagnostic.to_dict()
        gd_fix = groove_diagnostic.recommended_auto_fix
        merged_addendum = mutations.prompt_addendum
        if (
            not groove_diagnostic.is_on_target
            and gd_fix.prompt_addendum
            and gd_fix.prompt_addendum not in merged_addendum
        ):
            merged_addendum = " | ".join(
                p for p in (merged_addendum.strip(), gd_fix.prompt_addendum.strip()) if p
            )
        next_retake_at = mutations.retake_at_sec
        next_retake_end = mutations.retake_end_sec
        if gd_fix.retake_at_sec is not None and gd_fix.retake_end_sec is not None:
            next_retake_at = gd_fix.retake_at_sec
            next_retake_end = gd_fix.retake_end_sec
            weak_sec = gd_fix.retake_at_sec
            weak_end = gd_fix.retake_end_sec
        if (
            merged_addendum != mutations.prompt_addendum
            or next_retake_at != mutations.retake_at_sec
            or next_retake_end != mutations.retake_end_sec
        ):
            mutations = CriticMutations(
                pre_clean_vocals=mutations.pre_clean_vocals,
                remix_strength=mutations.remix_strength,
                retake_at_sec=next_retake_at,
                retake_end_sec=next_retake_end,
                chain_mrt3_role=mutations.chain_mrt3_role,
                prompt_addendum=merged_addendum,
            )
    if taste_affinity_score is not None:
        diagnostics["taste_affinity_score"] = round(float(taste_affinity_score), 4)
        diagnostics["taste_affinity_nudge"] = affinity_nudge
    if fallback_note:
        diagnostics["fallback_note"] = fallback_note

    return AdversarialCritique(
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        weak_section_start_sec=weak_sec,
        weak_section_end_sec=weak_end,
        dj_playability=dj_playability,
        overall_score=overall,
        pass_threshold=pass_threshold,
        passed=passed,
        hard_red_flags=tuple(hard_red_flags),
        harsh_verdict=verdict,
        mutations=mutations,
        scorer_source="deterministic_offline_dsp",
        model_used="",
        muse_critique_reasoning=muse_reasoning,
        audiobox_aesthetics=audiobox,
        clap2_metrics=clap2_metrics,
        taste_affinity_score=taste_affinity_score,
        diagnostics=diagnostics,
    )


def _prepare_upload_audio_path(audio_path: Path, tmp_dir: Path) -> tuple[Path, str]:
    """Encode a full-track MP3 preview (up to 210s @ 96k) for Gemini upload."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        preview_mp3 = tmp_dir / "adversarial_critic_preview.mp3"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-t",
                str(CRITIC_PREVIEW_MAX_SEC),
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "libmp3lame",
                "-b:a",
                CRITIC_PREVIEW_BITRATE,
                str(preview_mp3),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0 and preview_mp3.is_file() and preview_mp3.stat().st_size > 0:
            return preview_mp3, "audio/mpeg"

    suffix = audio_path.suffix.lower()
    mime_map = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".aiff": "audio/aiff",
        ".aif": "audio/aiff",
        ".flac": "audio/flac",
    }
    return audio_path, mime_map.get(suffix, "audio/wav")


def _extract_json_from_gemini_response(response: Any) -> dict[str, Any]:
    raw_text = getattr(response, "output_text", None) or getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        steps = getattr(response, "steps", None)
        if isinstance(steps, list):
            chunks: list[str] = []
            for step in steps:
                s_type = (
                    step.get("type") if isinstance(step, Mapping) else getattr(step, "type", "")
                )
                if s_type != "model_output":
                    continue
                content = (
                    step.get("content")
                    if isinstance(step, Mapping)
                    else getattr(step, "content", [])
                )
                for item in content or []:
                    i_type = (
                        item.get("type") if isinstance(item, Mapping) else getattr(item, "type", "")
                    )
                    if i_type == "text":
                        txt = (
                            item.get("text")
                            if isinstance(item, Mapping)
                            else getattr(item, "text", "")
                        )
                        if txt:
                            chunks.append(str(txt))
            raw_text = "".join(chunks)

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError("Gemini adversarial critic returned empty output")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise RuntimeError("Gemini adversarial critic output must be a JSON object")
    return parsed


def _invoke_gemini_audio_critic(
    *,
    audio_path: Path,
    prompt: str,
    model: str,
    client: Any,
) -> dict[str, Any]:
    """Upload audio via `client.files.upload` and evaluate with strict JSON schema."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="adv-critic-audio-"))
    uploaded_file: Any = None
    try:
        upload_path, mime_type = _prepare_upload_audio_path(audio_path, tmp_dir)

        files_api = getattr(client, "files", None)
        interactions_api = getattr(client, "interactions", None)
        if files_api is not None and callable(getattr(files_api, "upload", None)):
            uploaded_file = files_api.upload(file=str(upload_path))
            file_uri = getattr(uploaded_file, "uri", None)
            file_mime = getattr(uploaded_file, "mime_type", None) or mime_type
        else:
            file_uri = None
            file_mime = mime_type

        if interactions_api is not None and callable(getattr(interactions_api, "create", None)):
            audio_part: dict[str, Any]
            if file_uri:
                audio_part = {"type": "audio", "uri": str(file_uri), "mime_type": str(file_mime)}
            else:
                import base64

                audio_part = {
                    "type": "audio",
                    "data": base64.b64encode(upload_path.read_bytes()).decode("ascii"),
                    "mime_type": str(file_mime),
                }
            response = interactions_api.create(
                model=model,
                input=[
                    {"type": "text", "text": prompt},
                    audio_part,
                ],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ADVERSARIAL_CRITIC_JSON_SCHEMA,
                },
            )
            return _extract_json_from_gemini_response(response)

        from google.genai import types

        parts: list[Any] = [types.Part.from_text(text=prompt)]
        if uploaded_file is not None:
            parts.insert(0, uploaded_file)
        else:
            parts.insert(
                0, types.Part.from_bytes(data=upload_path.read_bytes(), mime_type=file_mime)
            )
        response = client.models.generate_content(
            model=model,
            contents=parts,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ADVERSARIAL_CRITIC_JSON_SCHEMA,
            ),
        )
        return _extract_json_from_gemini_response(response)
    finally:
        if uploaded_file is not None:
            file_name = getattr(uploaded_file, "name", None)
            delete_fn = getattr(getattr(client, "files", None), "delete", None)
            if file_name and callable(delete_fn):
                with contextlib.suppress(Exception):
                    delete_fn(name=file_name)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def evaluate_adversarial_critic(
    candidate_audio_path: Path,
    *,
    dsp_report: DSPAnalysisReport | None = None,
    target_genre: str = "uk_garage",
    is_private_unreleased: bool = True,
    clap2_anchor_sim: float | None = None,
    anchor_audio_path: Path | None = None,
    text_prompt: str = "",
    current_remix_strength: float = 0.65,
    taste_context: str = "",
    taste_affinity_score: float | None = None,
    profile: ProducerTasteProfile | None = None,
    pass_threshold: float | None = None,
    env: Mapping[str, str] | None = None,
    gemini_client: Any = None,
    audiobox_predictor: Callable[[Path], Mapping[str, float]] | None = None,
    clap2_cache_dir: Path | None = None,
    clap2_scorer: Callable[[Path, Path | None, str], tuple[float | None, float | None]]
    | None = None,
    vocal_hint: bool | None = None,
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    reference_groove_profile: ReferenceGrooveProfile | None = None,
    is_self_sculpt_polish: bool = False,
) -> AdversarialCritique:
    """Evaluate candidate audio across 5 harsh A&R axes with MuseCritic + Audiobox + CLAP2-L.

    Privacy invariant: NEVER invokes Gemini when `is_private_unreleased=True`.
    """
    if not candidate_audio_path.is_file():
        raise FileNotFoundError(f"Candidate audio file does not exist: {candidate_audio_path}")

    resolved_profile = profile if profile is not None else load_producer_taste_profile()
    threshold = (
        float(pass_threshold)
        if pass_threshold is not None
        else float(resolved_profile.pass_score_threshold)
    )
    resolved_dsp = dsp_report if dsp_report is not None else analyze_track(candidate_audio_path)
    is_lossy_dsp_source = (
        dsp_report is None and candidate_audio_path.suffix.lower() in LOSSY_AUDIO_EXTENSIONS
    )
    dsp_source_label = (
        "explicit_master_dsp"
        if dsp_report is not None
        else ("lossy_preview_audio" if is_lossy_dsp_source else "lossless_audio_file")
    )
    dsp_audit = _analyze_arrangement_and_artifacts(candidate_audio_path)
    ai_tell = compute_ai_tell_audit(
        candidate_audio_path, dsp_report=resolved_dsp, vocal_hint=vocal_hint
    )
    audiobox = compute_audiobox_aesthetics(
        candidate_audio_path,
        dsp_report=resolved_dsp,
        dsp_audit=dsp_audit,
        predictor=audiobox_predictor,
    )
    clap2 = compute_clap2_metrics(
        candidate_audio_path,
        anchor_audio_path=None if is_self_sculpt_polish else anchor_audio_path,
        text_prompt=text_prompt,
        explicit_anchor_sim=None if is_self_sculpt_polish else clap2_anchor_sim,
        cache_dir=clap2_cache_dir,
        scorer=clap2_scorer,
    )
    effective_anchor_sim = None if is_self_sculpt_polish else clap2.anchor_sim
    groove_diag = diagnose_club_groove(
        candidate_audio_path,
        target_genre=target_genre,
        melodic_density=str(melodic_density or "auto"),
        vocal_mode=str(vocal_mode or "auto"),
        dsp_report=resolved_dsp,
        clap2_anchor_sim=effective_anchor_sim,
        reference_profile=reference_groove_profile,
        is_self_sculpt_polish=is_self_sculpt_polish,
    )
    try:
        ep_stereo, ep_sr = load_stereo_audio(candidate_audio_path)
        ear_pleasure = measure_psychoacoustic_ear_pleasure(ep_stereo, ep_sr, bpm=resolved_dsp.bpm)
    except Exception:
        ear_pleasure = EarPleasureReport()
    source_env = env if env is not None else os.environ

    # Hard privacy wall: never send private unreleased audio to external Gemini APIs
    if is_private_unreleased:
        return _evaluate_deterministic_offline(
            candidate_audio_path,
            dsp_report=resolved_dsp,
            target_genre=target_genre,
            clap2_metrics=clap2,
            audiobox=audiobox,
            dsp_audit=dsp_audit,
            current_remix_strength=current_remix_strength,
            profile=resolved_profile,
            pass_threshold=threshold,
            taste_affinity_score=taste_affinity_score,
            ai_tell_audit=ai_tell,
            groove_diagnostic=groove_diag,
            is_lossy_dsp_source=is_lossy_dsp_source,
            dsp_source=dsp_source_label,
            fallback_note="private_unreleased_local_only",
            is_self_sculpt_polish=is_self_sculpt_polish,
        )

    from packages.agents.critic import resolve_gemini_audio_critic_model
    from packages.mcp_tutorial_vision import resolve_gemini_api_key

    client = gemini_client
    model = resolve_gemini_audio_critic_model(source_env)
    if client is None:
        try:
            api_key = resolve_gemini_api_key(source_env)
        except Exception:
            return _evaluate_deterministic_offline(
                candidate_audio_path,
                dsp_report=resolved_dsp,
                target_genre=target_genre,
                clap2_metrics=clap2,
                audiobox=audiobox,
                dsp_audit=dsp_audit,
                current_remix_strength=current_remix_strength,
                profile=resolved_profile,
                pass_threshold=threshold,
                taste_affinity_score=taste_affinity_score,
                ai_tell_audit=ai_tell,
                groove_diagnostic=groove_diag,
                is_lossy_dsp_source=is_lossy_dsp_source,
                dsp_source=dsp_source_label,
                fallback_note="gemini_api_key_missing",
                is_self_sculpt_polish=is_self_sculpt_polish,
            )
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
        except Exception as exc:
            return _evaluate_deterministic_offline(
                candidate_audio_path,
                dsp_report=resolved_dsp,
                target_genre=target_genre,
                clap2_metrics=clap2,
                audiobox=audiobox,
                dsp_audit=dsp_audit,
                current_remix_strength=current_remix_strength,
                profile=resolved_profile,
                pass_threshold=threshold,
                taste_affinity_score=taste_affinity_score,
                ai_tell_audit=ai_tell,
                groove_diagnostic=groove_diag,
                is_lossy_dsp_source=is_lossy_dsp_source,
                dsp_source=dsp_source_label,
                fallback_note=f"gemini_client_init_error:{type(exc).__name__}",
                is_self_sculpt_polish=is_self_sculpt_polish,
            )

    bpm_win = resolved_profile.bpm_window_for(target_genre)
    rubric_note = (
        "Rubric Mode: instrumental_club (pure club instrumental — DO NOT penalize for missing "
        "vocals and DO NOT emit vocal_bleed; judge ruthlessly on unforgettable rhythmic/bass "
        "hook identity, human drum pocket, ear-pleasure warmth vs 2.5-5 kHz harshness, and "
        "whether a touring headliner DJ would actually buy and drop this).\n"
        if ai_tell.rubric_mode == "instrumental_club"
        else "Rubric Mode: vocal_club (audit vocal hook memorability, human attitude, clarity, "
        "de-reverb cleanliness, ear-pleasure warmth, kick-bass pocket, and headliner DJ appeal).\n"
    )
    dur_sec = float(dsp_audit.get("duration_sec", 0.0))
    late_rep_win = dsp_audit.get("late_repetition_window_sec")
    late_rep_line = (
        f"Late-Track Repetition Telemetry: vocal-band monotony window={late_rep_win} "
        f"(sim={float(dsp_audit.get('late_track_repetition_score', 0.0)):.4f}) — "
        "audit carefully for stuck vocal chop loops.\n"
        if late_rep_win
        else ""
    )
    v_mode_norm = str(vocal_mode or "").strip().lower()
    m_dens_norm = str(melodic_density or "").strip().lower()
    hit_dna_audit_line = (
        "HIT-RECORD HUMAN AUTHENTICITY & LYRIC AUDIT (CRITICAL):\n"
        "- Listen carefully to ANY sung/spoken words: if the vocalist sings arrangement stage "
        "directions ('minimal rolling groove', 'tightening snare', 'build up', 'drop one'), "
        "emit 'sung_stage_directions' in hard_red_flags and score "
        "transformation_originality <= 4.0.\n"
        "- Ruthlessly penalize cheesy AI-written pop verses/cliches ('neon lights', 'shadows', "
        "'room goes dark', 'hands up high', 'never stop the motion', continuous pop ballad "
        "singing over club drops). Real underground hits use minimal 2-5 word build hooks, "
        "micro-chops, or pure instrumental drops.\n"
        + (
            f"- Requested Vocal Mode: `{v_mode_norm}`. "
            + (
                "Drops should stay predominantly instrumental after the build hook.\n"
                if v_mode_norm == "build_hook_only"
                else (
                    "Track MUST have zero vocals; penalize any stray singing.\n"
                    if v_mode_norm == "instrumental_dub"
                    else "\n"
                )
            )
            if v_mode_norm and v_mode_norm != "auto"
            else ""
        )
        + (
            f"- Requested Melodic Density: `{m_dens_norm}`. "
            + (
                "STRICTLY NON-MELODIC / RAW PERCUSSIVE GROOVE requested: penalize lush Rhodes "
                "ballad progressions or busy melodic pop leads; reward hypnotic drum + mono sub "
                "dominance and negative space!\n"
                if m_dens_norm == "percussive_raw"
                else "\n"
            )
            if m_dens_norm and m_dens_norm != "auto"
            else ""
        )
    )
    detected_gaps_txt = (
        "; ".join(f"{g.symptom}: {g.why_it_failed}" for g in groove_diag.diagnosed_gaps)
        if groove_diag.diagnosed_gaps
        else "none"
    )
    veteran_producer_bar = (
        "VETERAN HIT-PRODUCER & HEADLINER DJ A&R CALIBRATION (STRICT ANTI-INFLATION RULE):\n"
        "- DO NOT hand out easy 9.0+ scores! Assume every candidate starts at 5.5/10 until the "
        "ACTUAL AUDIO proves a touring pro DJ (Sammy Virji, Chris Stussy, PAWSA, Chris Lake, "
        "Interplanetary Criminal, Overmono) would genuinely drop it at 1 AM in front of 2,000 "
        "people and get an instant crowd reaction.\n"
        "- CALIBRATION ANCHORS:\n"
        "  * 0.0-4.5: Broken, static, garbled, off-genre, or sung stage directions.\n"
        "  * 5.0-6.8 (FAIL): Technically 'clean' AI background loop or Ableton template — drums "
        "and sub sound fine, BUT there is ZERO unforgettable hook/centerpiece, flat repetitive "
        "4-bar looping with no ear-candy, brittle 2.5-5 kHz digital plastic glare, or a sterile "
        "robotic textbook intro/outro. YOU MUST FAIL THESE (< 7.5) so Autopilot fixes them!\n"
        "  * 6.9-8.2 (FAIL - RETRY): Promising bedroom demo with decent pocket, but missing "
        "either a memorable earworm hook, genuine tension-and-release silence before drops, "
        "warm expensive analog low-mid weight, or a real Drop 2 switch-up.\n"
        "  * 8.5-9.2 (PASS - PRO DJ RECORD): Unmistakable crowd-moment hook within 30s, "
        "infectious human groove & 4-bar ear-candy, warm non-fatiguing ear-pleasure tone, "
        "goosebump tension-breath drop payoff, and real Drop 2 evolution.\n"
        "  * 9.3-10.0 (RARE ANTHEM): Certified chart-topping club classic.\n"
        "- THREE MANDATORY PRODUCER RED FLAGS (emit in hard_red_flags whenever heard):\n"
        "  1. 'generic_loop_no_hook' — clean drums/bass but forgettable background loop with "
        "no memorable hook/riff/vocal centerpiece or lifeless copy-paste bars.\n"
        "  2. 'fatiguing_digital_harshness' — harsh brittle 2.5-5 kHz AI glare, plastic synths, "
        "or thin hollow chest-punch that hurts the ear on loud speakers.\n"
        "  3. 'robotic_textbook_intro_or_outro' — artificial copy-pasted dead loop intro/outro "
        "that kills momentum instead of grabbing the listener.\n"
        "  4. 'dubstep_or_broken_2step_drift' — for uk_garage / speed_garage, FAIL immediately "
        "(groove_pocket <= 5.5) if the track sounds like half-time dubstep (snare slamming on "
        "beat 3), dark 140 bass/brostep wobble/growl, or an awkward broken 2-step beat with "
        "missing kicks instead of today's bouncy 4-on-the-floor (4x4) modern UKG / Speed Garage.\n"
        "- MID-TRACK GENRE WHIPLASH CHECK: If the breakdown between Drop 1 and Drop 2 switches "
        "into rock guitars, cheesy EDM chords, or tropical marimba plucks, emit "
        "'mid_track_genre_whiplash', score arrangement_energy_arc <= 6.5, and set "
        "retake_at_sec/retake_end_sec to replace ONLY that breakdown.\n"
        f"- Booly Unique Signature Target: {groove_diag.booly_signature_twist}\n"
        f"- Automated DSP Defect Signals (factual only): {detected_gaps_txt}\n"
    )
    prompt = (
        f"You are a brutally honest veteran record producer and headliner London club A&R "
        f"auditing the FULL TRACK (up to {CRITIC_PREVIEW_MAX_SEC} seconds) of a "
        f"'{target_genre.replace('_', ' ')}' club track (target BPM {bpm_win.min_bpm:.0f}-"
        f"{bpm_win.max_bpm:.0f}, sweet spot {bpm_win.sweet_spot_bpm:.0f}). "
        f"Pass threshold is {threshold:.1f}/10.0 AND zero hard_red_flags.\n"
        "FIRST-PRIORITY AUDIO INTEGRITY CHECK: Immediately audit whether the audio contains "
        "broadband white noise, static, metallic diffusion blowup, or a sudden mid-track "
        "collapse into silence/unrelated noise. If static, white noise, or blowup is present, "
        "assign 0.0 across all 5 axes and include 'static_or_white_noise' in hard_red_flags.\n"
        "FULL-TRACK SECOND-HALF AUDIT (01:30-03:30): Listen all the way through Drop 2 and the "
        "outro! Specifically inspect for stuck loops, phrase fatigue, or energy collapse.\n"
        + veteran_producer_bar
        + hit_dna_audit_line
        + rubric_note
        + "MUSECRITIC PROTOCOL: Populate `muse_critique_reasoning` FIRST — brutally diagnosing "
        "(1) groove & human micro-pocket, (2) hook memorability & originality (would a crowd "
        "remember this 10s later?), (3) ear-pleasure frequency warmth vs 2.5-5 kHz harshness & "
        "artifacts, (4) tension-breath-release & Drop 2 evolution, and (5) honest 'would I "
        "actually play this at 1 AM?' verdict — BEFORE assigning the five numeric scores.\n"
        f"Raw Factual DSP Telemetry (do NOT let clean numbers inflate musical scores!): "
        f"duration_sec={dur_sec:.1f}s, bpm={resolved_dsp.bpm:.2f}, "
        f"key={resolved_dsp.key_camelot}, swing={resolved_dsp.swing_ratio_pct:.1f}%, "
        f"lufs={resolved_dsp.integrated_lufs:.2f}, "
        f"true_peak={resolved_dsp.true_peak_dbtp:.2f} dBTP, "
        f"crest={resolved_dsp.crest_factor_db:.2f} dB, "
        f"sub_mono_120hz={resolved_dsp.sub_mono_correlation_120hz:.4f}, "
        f"ear_harshness_2p5_5khz={ear_pleasure.ear_harshness_2p5_5khz:.3f} (>0.55=harsh), "
        f"chest_warmth_100_220hz={ear_pleasure.chest_warmth_100_220hz:.3f}, "
        f"loop_monotony_index={ear_pleasure.loop_monotony_index:.3f} (>0.95=repetitive loop), "
        f"drop_breath_contrast_db={ear_pleasure.drop_breath_contrast_db:.1f} dB, "
        f"hf_shimmer_6_14khz={ai_tell.hf_shimmer_index:.3f}, "
        f"low_mid_mud={ai_tell.low_mid_mud_ratio:.3f}.\n"
        + late_rep_line
        + f"CLAP2-L ({clap2.model_id}): anchor_sim={effective_anchor_sim}, "
        f"text_sim={clap2.text_sim}, current_remix_strength={current_remix_strength:g}.\n"
        + (
            "SELF-SCULPT MIXDOWN POLISH MODE: This track is a non-destructive v1->v2 stem mix "
            "polish of our own original track. NEVER emit 'timid_remix' — judge purely on club "
            "groove, hook memorability, warm bass punch, and DJ playability.\n"
            if is_self_sculpt_polish
            else (
                f"Hard red flags to enforce strictly: "
                f"{', '.join(resolved_profile.hard_red_flags)}, "
                "generic_loop_no_hook, fatiguing_digital_harshness, "
                "robotic_textbook_intro_or_outro. "
                f"Flag 'timid_remix' if clap2_anchor_sim > "
                f"{resolved_profile.timid_remix_clap2_threshold:.2f} "
                "or the track barely transforms the original.\n"
            )
        )
        + "MINIMAL-VOCAL CLUB HOOK RULE: Authentic UKG / Speed Garage / Bassline / Tech House "
        "club weapons intentionally use sparse pitched vocal chops, rave shouts, or an elastic "
        "bassline riff as the centerpiece hook instead of full pop verses. Do NOT emit "
        "'generic_loop_no_hook' solely because lyrics are minimal if the bassline/vocal-chop "
        "hook and arrangement breakdowns genuinely evolve.\n"
        + (f"Producer Taste Memory: {taste_context}\n" if taste_context.strip() else "")
        + "Score all 5 axes strictly (0.0-10.0) using the anti-inflation calibration above. "
        "Whenever the track fails, emit concrete musical/psychoacoustic fixes in "
        "mutations.prompt_addendum (and weak_section_start_sec/weak_section_end_sec + "
        "mutations.retake_at_sec/retake_end_sec for localized 8-24s repairs). "
        "Return ONLY valid JSON matching the required schema."
    )

    try:
        parsed = _invoke_gemini_audio_critic(
            audio_path=candidate_audio_path,
            prompt=prompt,
            model=model,
            client=client,
        )
        raw_muse = parsed.get("muse_critique_reasoning")
        muse_reasoning: dict[str, str] = (
            {str(k): str(v) for k, v in raw_muse.items()} if isinstance(raw_muse, Mapping) else {}
        )
        groove = clamp_score(parsed.get("groove_pocket"))
        orig = clamp_score(parsed.get("transformation_originality"))
        mix_audit = clamp_score(parsed.get("mix_artifact_audit"))
        arc = clamp_score(parsed.get("arrangement_energy_arc"))
        dj_play = clamp_score(parsed.get("dj_playability"))
        weak_sec = _normalize_optional_sec(parsed.get("weak_section_start_sec"))
        weak_end = _normalize_optional_sec(parsed.get("weak_section_end_sec"))
        if weak_sec is None:
            weak_end = None
        elif (weak_end is None or weak_end <= weak_sec + 1.0) and dur_sec > weak_sec + 4.0:
            derived_end = min(round(dur_sec - 2.0, 2), round(weak_sec + 16.0, 2))
            weak_end = derived_end if derived_end > weak_sec + 1.0 else None
        elif weak_end is not None and weak_end <= weak_sec + 1.0:
            weak_end = None

        raw_flags = parsed.get("hard_red_flags") or []
        llm_flags = (
            [str(f).strip() for f in raw_flags if str(f).strip()]
            if isinstance(raw_flags, list)
            else []
        )
        merged_flags = _collect_deterministic_red_flags(
            dsp_report=resolved_dsp,
            clap2_anchor_sim=effective_anchor_sim,
            dsp_audit=dsp_audit,
            profile=resolved_profile,
            existing_flags=llm_flags,
            rubric_mode=ai_tell.rubric_mode,
            is_lossy_dsp_source=is_lossy_dsp_source,
            groove_diagnostic=groove_diag,
            is_self_sculpt_polish=is_self_sculpt_polish,
        )
        # Wave 23 deterministic psychoacoustic & monotony backstops
        if (
            ear_pleasure.ear_harshness_2p5_5khz > 0.92
            and "fatiguing_digital_harshness" not in merged_flags
        ):
            merged_flags.append("fatiguing_digital_harshness")
        if (
            dur_sec >= 75.0
            and ear_pleasure.loop_monotony_index > 0.975
            and "generic_loop_no_hook" not in merged_flags
        ):
            merged_flags.append("generic_loop_no_hook")

        raw_overall = compute_weighted_overall_score(
            groove_pocket=groove,
            transformation_originality=orig,
            mix_artifact_audit=mix_audit,
            arrangement_energy_arc=arc,
            dj_playability=dj_play,
            weights=resolved_profile.axis_weights,
        )
        overall, affinity_nudge = _apply_taste_affinity_calibration(
            raw_overall, taste_affinity_score
        )
        # Wave 37: Prevent spurious `generic_loop_no_hook` hard-kills on genuinely evolving
        # minimal-vocal club rollers (verified high groove + low monotony + strong arrangement).
        if (
            "generic_loop_no_hook" in merged_flags
            and overall >= threshold
            and groove_diag.groove_match_score >= 9.0
            and ear_pleasure.loop_monotony_index < 0.85
            and arc >= 7.8
            and orig >= 7.5
        ):
            merged_flags = [f for f in merged_flags if f != "generic_loop_no_hook"]
        passed = overall >= threshold and len(merged_flags) == 0

        raw_mut_val = parsed.get("mutations")
        raw_mut: Mapping[str, Any] = raw_mut_val if isinstance(raw_mut_val, Mapping) else {}
        mut_retake_at = _normalize_optional_sec(raw_mut.get("retake_at_sec", weak_sec))
        mut_retake_end = _normalize_optional_sec(raw_mut.get("retake_end_sec", weak_end))
        if mut_retake_at is None:
            mut_retake_end = None
        elif (mut_retake_end is None or mut_retake_end <= mut_retake_at + 1.0) and (
            dur_sec > mut_retake_at + 4.0
        ):
            derived_mut_end = min(round(dur_sec - 2.0, 2), round(mut_retake_at + 16.0, 2))
            mut_retake_end = derived_mut_end if derived_mut_end > mut_retake_at + 1.0 else None
        elif mut_retake_end is not None and mut_retake_end <= mut_retake_at + 1.0:
            mut_retake_end = None

        gd_fix = groove_diag.recommended_auto_fix
        if gd_fix.retake_at_sec is not None and gd_fix.retake_end_sec is not None:
            if mut_retake_at is None or mut_retake_end is None:
                mut_retake_at = gd_fix.retake_at_sec
                mut_retake_end = gd_fix.retake_end_sec
            if weak_sec is None or weak_end is None:
                weak_sec = gd_fix.retake_at_sec
                weak_end = gd_fix.retake_end_sec

        llm_prompt_addendum = str(raw_mut.get("prompt_addendum") or "").strip()
        if (
            not groove_diag.is_on_target
            and gd_fix.prompt_addendum
            and gd_fix.prompt_addendum not in llm_prompt_addendum
        ):
            llm_prompt_addendum = " | ".join(
                p
                for p in (
                    llm_prompt_addendum,
                    gd_fix.prompt_addendum.strip(),
                )
                if p
            )

        mutations = CriticMutations(
            pre_clean_vocals=bool(raw_mut.get("pre_clean_vocals", "vocal_bleed" in merged_flags)),
            remix_strength=clamp_remix_strength(
                raw_mut.get("remix_strength"),
                default=clamp_remix_strength(current_remix_strength),
            ),
            retake_at_sec=mut_retake_at,
            retake_end_sec=mut_retake_end,
            chain_mrt3_role=_normalize_mrt3_role(raw_mut.get("chain_mrt3_role")),
            prompt_addendum=llm_prompt_addendum,
        )
        verdict = str(parsed.get("harsh_verdict") or "").strip() or (
            f"{'PASS' if passed else 'KILL'} ({overall:.2f}/{threshold:.1f})"
        )

        diag: dict[str, Any] = {
            **dsp_audit,
            "dsp_source": dsp_source_label,
            "rubric_mode": ai_tell.rubric_mode,
            "ai_tell_audit": ai_tell.to_dict(),
            "ear_pleasure": ear_pleasure.to_dict(),
            "groove_diagnostic": groove_diag.to_dict(),
            "clap2_anchor_sim": effective_anchor_sim,
            "clap2_text_sim": clap2.text_sim,
            "tunejury_preference_score": clap2.tunejury_preference_score,
            "audiobox_mean": audiobox.mean_score,
            "dsp_bpm": resolved_dsp.bpm,
            "dsp_lufs": resolved_dsp.integrated_lufs,
            "dsp_true_peak_dbtp": resolved_dsp.true_peak_dbtp,
            "dsp_crest_factor_db": resolved_dsp.crest_factor_db,
            "dsp_sub_mono_120hz": resolved_dsp.sub_mono_correlation_120hz,
        }
        if taste_affinity_score is not None:
            diag["taste_affinity_score"] = round(float(taste_affinity_score), 4)
            diag["taste_affinity_nudge"] = affinity_nudge

        return AdversarialCritique(
            groove_pocket=groove,
            transformation_originality=orig,
            mix_artifact_audit=mix_audit,
            arrangement_energy_arc=arc,
            weak_section_start_sec=weak_sec,
            weak_section_end_sec=weak_end,
            dj_playability=dj_play,
            overall_score=overall,
            pass_threshold=threshold,
            passed=passed,
            hard_red_flags=tuple(merged_flags),
            harsh_verdict=verdict,
            mutations=mutations,
            scorer_source="gemini_3_5_flash_lite",
            model_used=model,
            muse_critique_reasoning=muse_reasoning,
            audiobox_aesthetics=audiobox,
            clap2_metrics=clap2,
            taste_affinity_score=taste_affinity_score,
            diagnostics=diag,
        )
    except Exception as exc:
        return _evaluate_deterministic_offline(
            candidate_audio_path,
            dsp_report=resolved_dsp,
            target_genre=target_genre,
            clap2_metrics=clap2,
            audiobox=audiobox,
            dsp_audit=dsp_audit,
            current_remix_strength=current_remix_strength,
            profile=resolved_profile,
            pass_threshold=threshold,
            taste_affinity_score=taste_affinity_score,
            ai_tell_audit=ai_tell,
            groove_diagnostic=groove_diag,
            is_lossy_dsp_source=is_lossy_dsp_source,
            dsp_source=dsp_source_label,
            fallback_note=f"gemini_critic_fallback:{type(exc).__name__}",
        )
