"""Harsh 5-Axis Adversarial Audio Critic (Pass 6).

Scores candidate club mixes across five 0.0-10.0 axes:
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
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from packages.agents.critic import resolve_gemini_audio_critic_model
from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import analyze_track, load_stereo_audio, to_mono
from packages.mcp_tutorial_vision import resolve_gemini_api_key
from packages.orchestrator.taste_memory import (
    ProducerTasteProfile,
    load_producer_taste_profile,
)

MIN_MUTATION_REMIX_STRENGTH = 0.25
MAX_MUTATION_REMIX_STRENGTH = 0.92
ALLOWED_MRT3_ROLES: tuple[str, ...] = ("bass", "percussion", "synth", "groove", "pads")

ADVERSARIAL_CRITIC_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groove_pocket": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "transformation_originality": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "mix_artifact_audit": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "arrangement_energy_arc": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "weak_section_start_sec": {"type": ["number", "null"], "minimum": 0.0},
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
class CriticMutations:
    """Structured parameter mutations emitted for the next autopilot attempt."""

    pre_clean_vocals: bool = False
    remix_strength: float = 0.68
    retake_at_sec: float | None = None
    chain_mrt3_role: str | None = None
    prompt_addendum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre_clean_vocals": bool(self.pre_clean_vocals),
            "remix_strength": clamp_remix_strength(self.remix_strength),
            "retake_at_sec": _normalize_optional_sec(self.retake_at_sec),
            "chain_mrt3_role": _normalize_mrt3_role(self.chain_mrt3_role),
            "prompt_addendum": self.prompt_addendum.strip(),
        }


@dataclass(frozen=True)
class AdversarialCritique:
    """Complete 5-axis harsh critic report with weighted score, pass decision, and mutations."""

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
    scorer_source: str = "deterministic_offline_dsp"
    model_used: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "groove_pocket": round(self.groove_pocket, 2),
            "transformation_originality": round(self.transformation_originality, 2),
            "mix_artifact_audit": round(self.mix_artifact_audit, 2),
            "arrangement_energy_arc": round(self.arrangement_energy_arc, 2),
            "weak_section_start_sec": self.weak_section_start_sec,
            "dj_playability": round(self.dj_playability, 2),
            "overall_score": round(self.overall_score, 2),
            "pass_threshold": round(self.pass_threshold, 2),
            "passed": bool(self.passed),
            "hard_red_flags": list(self.hard_red_flags),
            "harsh_verdict": self.harsh_verdict,
            "mutations": self.mutations.to_dict(),
            "scorer_source": self.scorer_source,
            "model_used": self.model_used,
            "diagnostics": dict(self.diagnostics),
        }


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
    """Deterministic DSP audit for weak sections, metallic harshness, and vocal-band bleed."""
    stereo, sr = load_stereo_audio(audio_path)
    mono = to_mono(stereo)
    duration_sec = float(mono.size) / float(max(sr, 1))

    if mono.size < max(sr // 2, 256):
        return {
            "duration_sec": round(duration_sec, 2),
            "weak_section_start_sec": None,
            "energy_contrast_db": 0.0,
            "metallic_harshness_ratio": 0.0,
            "center_vocal_energy_ratio": 0.0,
        }

    # Segment into ~4-8 second windows to detect energy arc & weakest middle section
    win_sec = 4.0 if duration_sec < 32.0 else 8.0
    win_samples = max(256, int(win_sec * sr))
    rms_vals: list[tuple[float, float]] = []
    for start_idx in range(0, mono.size, win_samples):
        seg = mono[start_idx : start_idx + win_samples]
        if seg.size < win_samples // 4:
            continue
        rms = float(np.sqrt(np.mean(seg**2)) + 1e-9)
        rms_vals.append((round(start_idx / float(sr), 2), rms))

    if len(rms_vals) >= 3:
        rms_only = [r for _, r in rms_vals]
        max_rms = max(rms_only)
        min_rms = min(rms_only)
        energy_contrast_db = round(20.0 * math.log10(max(max_rms, 1e-9) / max(min_rms, 1e-9)), 2)
        interior = rms_vals[1:-1] if len(rms_vals) > 2 else rms_vals
        weak_ts, weak_rms = min(interior, key=lambda pair: pair[1])
        weak_section_start_sec: float | None = weak_ts if weak_rms < max_rms * 0.78 else None
    else:
        energy_contrast_db = 3.0
        weak_section_start_sec = None

    # Spectral audit: high-band metallic harshness (> 6.5 kHz) and center vocal-band ratio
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

    return {
        "duration_sec": round(duration_sec, 2),
        "weak_section_start_sec": weak_section_start_sec,
        "energy_contrast_db": energy_contrast_db,
        "metallic_harshness_ratio": round(metallic_ratio, 4),
        "center_vocal_energy_ratio": round(center_vocal_ratio, 4),
    }


def _collect_deterministic_red_flags(
    *,
    dsp_report: DSPAnalysisReport,
    clap2_anchor_sim: float | None,
    dsp_audit: Mapping[str, Any],
    profile: ProducerTasteProfile,
    existing_flags: list[str] | None = None,
) -> list[str]:
    flags = list(dict.fromkeys(str(f).strip() for f in (existing_flags or []) if str(f).strip()))
    if (
        clap2_anchor_sim is not None
        and clap2_anchor_sim > profile.timid_remix_clap2_threshold
        and "timid_remix" not in flags
    ):
        flags.append("timid_remix")
    if dsp_report.sub_mono_correlation_120hz < 0.85 and "sub_phase_collapse" not in flags:
        flags.append("sub_phase_collapse")
    if (
        dsp_report.true_peak_dbtp > -0.95 or dsp_report.crest_factor_db < 5.5
    ) and "clipping_or_squashed" not in flags:
        flags.append("clipping_or_squashed")
    if float(dsp_audit.get("metallic_harshness_ratio", 0.0)) > 0.42 and (
        "metallic_artifacts" not in flags
    ):
        flags.append("metallic_artifacts")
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
    if retake_sec is not None:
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
        chain_mrt3_role=mrt3_role,
        prompt_addendum=" ".join(addendum_parts).strip(),
    )


def _evaluate_deterministic_offline(
    candidate_audio_path: Path,
    *,
    dsp_report: DSPAnalysisReport,
    target_genre: str,
    clap2_anchor_sim: float | None,
    current_remix_strength: float,
    profile: ProducerTasteProfile,
    pass_threshold: float,
    fallback_note: str | None = None,
) -> AdversarialCritique:
    """Deterministic offline DSP + heuristic 5-axis critic (zero network/external calls)."""
    audit = _analyze_arrangement_and_artifacts(candidate_audio_path)
    bpm_win = profile.bpm_window_for(target_genre)

    # 1. Groove pocket (BPM window + swing alignment + crest punch)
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
    groove_pocket = clamp_score(bpm_pts + swing_pts + crest_pts)

    # 2. Transformation originality (penalize timid remix clap2_anchor_sim > 0.94 heavily)
    if clap2_anchor_sim is None:
        orig_score = 7.4 + min(1.8, max(0.0, (current_remix_strength - 0.45) * 3.5))
    elif clap2_anchor_sim > profile.timid_remix_clap2_threshold:
        # Timid remix: cap score sharply
        excess = clap2_anchor_sim - profile.timid_remix_clap2_threshold
        orig_score = max(2.5, 5.4 - excess * 35.0)
    elif clap2_anchor_sim < 0.55:
        orig_score = 6.8
    else:
        # Sweet spot around 0.76 - 0.88: retains hook while boldly transforming
        sweet_dist = abs(clap2_anchor_sim - 0.82)
        orig_score = max(6.8, 9.5 - sweet_dist * 10.0)
    transformation_originality = clamp_score(orig_score)

    # 3. Mix artifact audit (sub mono + true peak + crest + low metallic harshness)
    metallic_ratio = float(audit.get("metallic_harshness_ratio", 0.0))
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
    mix_artifact_audit = clamp_score(sub_pts + tp_pts + clean_hf_pts)

    # 4. Arrangement energy arc
    contrast_db = float(audit.get("energy_contrast_db", 3.0))
    weak_sec = _normalize_optional_sec(audit.get("weak_section_start_sec"))
    arc_base = 8.9 if contrast_db >= 4.0 else (7.6 + contrast_db * 0.3)
    if weak_sec is not None:
        arc_base -= 0.7
    arrangement_energy_arc = clamp_score(arc_base)

    # 5. DJ playability (LUFS club window, sub mono, BPM lock, true peak)
    lufs_err = abs(dsp_report.integrated_lufs - (-8.6))
    lufs_pts = max(1.0, 3.5 - 0.35 * lufs_err)
    dj_sub_pts = 3.5 if dsp_report.sub_mono_correlation_120hz >= 0.90 else 1.8
    dj_headroom_pts = 3.0 if dsp_report.true_peak_dbtp <= -1.0 else 1.0
    dj_playability = clamp_score(lufs_pts + dj_sub_pts + dj_headroom_pts)

    hard_red_flags = _collect_deterministic_red_flags(
        dsp_report=dsp_report,
        clap2_anchor_sim=clap2_anchor_sim,
        dsp_audit=audit,
        profile=profile,
    )

    overall = compute_weighted_overall_score(
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        dj_playability=dj_playability,
        weights=profile.axis_weights,
    )
    passed = overall >= pass_threshold and len(hard_red_flags) == 0

    mutations = _derive_mutations_from_scores(
        current_remix_strength=current_remix_strength,
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        weak_section_start_sec=weak_sec,
        hard_red_flags=hard_red_flags,
        target_genre=target_genre,
    )

    if passed:
        genre_label = target_genre.replace("_", " ")
        verdict = (
            f"PASS ({overall:.2f}/{pass_threshold:.1f}): Club-ready {genre_label} "
            f"pocket ({dsp_report.bpm:.1f} BPM, sub mono "
            f"{dsp_report.sub_mono_correlation_120hz:.2f}, "
            f"{dsp_report.integrated_lufs:.1f} LUFS) with zero hard red flags."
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
        **audit,
        "clap2_anchor_sim": clap2_anchor_sim,
        "dsp_bpm": dsp_report.bpm,
        "dsp_lufs": dsp_report.integrated_lufs,
        "dsp_true_peak_dbtp": dsp_report.true_peak_dbtp,
        "dsp_crest_factor_db": dsp_report.crest_factor_db,
        "dsp_sub_mono_120hz": dsp_report.sub_mono_correlation_120hz,
    }
    if fallback_note:
        diagnostics["fallback_note"] = fallback_note

    return AdversarialCritique(
        groove_pocket=groove_pocket,
        transformation_originality=transformation_originality,
        mix_artifact_audit=mix_artifact_audit,
        arrangement_energy_arc=arrangement_energy_arc,
        weak_section_start_sec=weak_sec,
        dj_playability=dj_playability,
        overall_score=overall,
        pass_threshold=pass_threshold,
        passed=passed,
        hard_red_flags=tuple(hard_red_flags),
        harsh_verdict=verdict,
        mutations=mutations,
        scorer_source="deterministic_offline_dsp",
        model_used="",
        diagnostics=diagnostics,
    )


def _prepare_upload_audio_path(audio_path: Path, tmp_dir: Path) -> tuple[Path, str]:
    """Encode a compact 90s MP3 preview for Gemini upload (fallback to original file)."""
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
                "90",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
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

        # Compatibility fallback for mocked clients exposing `models.generate_content`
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
    current_remix_strength: float = 0.65,
    taste_context: str = "",
    profile: ProducerTasteProfile | None = None,
    pass_threshold: float | None = None,
    env: Mapping[str, str] | None = None,
    gemini_client: Any = None,
) -> AdversarialCritique:
    """Evaluate a candidate audio render across 5 harsh A&R club axes.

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
    source_env = env if env is not None else os.environ

    # Hard privacy wall: never send private unreleased audio to external Gemini APIs
    if is_private_unreleased:
        return _evaluate_deterministic_offline(
            candidate_audio_path,
            dsp_report=resolved_dsp,
            target_genre=target_genre,
            clap2_anchor_sim=clap2_anchor_sim,
            current_remix_strength=current_remix_strength,
            profile=resolved_profile,
            pass_threshold=threshold,
            fallback_note="private_unreleased_local_only",
        )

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
                clap2_anchor_sim=clap2_anchor_sim,
                current_remix_strength=current_remix_strength,
                profile=resolved_profile,
                pass_threshold=threshold,
                fallback_note="gemini_api_key_missing",
            )
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
        except Exception as exc:
            return _evaluate_deterministic_offline(
                candidate_audio_path,
                dsp_report=resolved_dsp,
                target_genre=target_genre,
                clap2_anchor_sim=clap2_anchor_sim,
                current_remix_strength=current_remix_strength,
                profile=resolved_profile,
                pass_threshold=threshold,
                fallback_note=f"gemini_client_init_error:{type(exc).__name__}",
            )

    dsp_audit = _analyze_arrangement_and_artifacts(candidate_audio_path)
    bpm_win = resolved_profile.bpm_window_for(target_genre)
    prompt = (
        f"You are a ruthless London club A&R and mastering engineer auditing a "
        f"'{target_genre.replace('_', ' ')}' remix (target BPM {bpm_win.min_bpm:.0f}-"
        f"{bpm_win.max_bpm:.0f}, sweet spot {bpm_win.sweet_spot_bpm:.0f}). "
        f"Pass threshold is {threshold:.1f}/10.0 AND zero hard_red_flags.\n"
        f"DSP Telemetry: bpm={resolved_dsp.bpm:.2f}, key={resolved_dsp.key_camelot}, "
        f"swing={resolved_dsp.swing_ratio_pct:.1f}%, lufs={resolved_dsp.integrated_lufs:.2f}, "
        f"true_peak={resolved_dsp.true_peak_dbtp:.2f} dBTP, "
        f"crest={resolved_dsp.crest_factor_db:.2f} dB, "
        f"sub_mono_120hz={resolved_dsp.sub_mono_correlation_120hz:.4f}, "
        f"clap2_anchor_sim={clap2_anchor_sim}, current_remix_strength={current_remix_strength:g}.\n"
        f"Hard red flags to check strictly: {', '.join(resolved_profile.hard_red_flags)}. "
        f"Flag 'timid_remix' if clap2_anchor_sim > "
        f"{resolved_profile.timid_remix_clap2_threshold:.2f} "
        "or the track barely transforms the original.\n"
        + (f"Producer Taste Memory: {taste_context}\n" if taste_context.strip() else "")
        + "Score all 5 axes strictly (0.0-10.0), identify weak_section_start_sec if any section "
        "loses energy, and output concrete next-attempt mutations "
        "(remix_strength strictly 0.25-0.92). "
        "Return ONLY valid JSON matching the required schema."
    )

    try:
        parsed = _invoke_gemini_audio_critic(
            audio_path=candidate_audio_path,
            prompt=prompt,
            model=model,
            client=client,
        )
        groove = clamp_score(parsed.get("groove_pocket"))
        orig = clamp_score(parsed.get("transformation_originality"))
        mix_audit = clamp_score(parsed.get("mix_artifact_audit"))
        arc = clamp_score(parsed.get("arrangement_energy_arc"))
        dj_play = clamp_score(parsed.get("dj_playability"))
        weak_sec = _normalize_optional_sec(parsed.get("weak_section_start_sec"))

        raw_flags = parsed.get("hard_red_flags") or []
        llm_flags = (
            [str(f).strip() for f in raw_flags if str(f).strip()]
            if isinstance(raw_flags, list)
            else []
        )
        merged_flags = _collect_deterministic_red_flags(
            dsp_report=resolved_dsp,
            clap2_anchor_sim=clap2_anchor_sim,
            dsp_audit=dsp_audit,
            profile=resolved_profile,
            existing_flags=llm_flags,
        )

        overall = compute_weighted_overall_score(
            groove_pocket=groove,
            transformation_originality=orig,
            mix_artifact_audit=mix_audit,
            arrangement_energy_arc=arc,
            dj_playability=dj_play,
            weights=resolved_profile.axis_weights,
        )
        passed = overall >= threshold and len(merged_flags) == 0

        raw_mut_val = parsed.get("mutations")
        raw_mut: Mapping[str, Any] = raw_mut_val if isinstance(raw_mut_val, Mapping) else {}
        mutations = CriticMutations(
            pre_clean_vocals=bool(raw_mut.get("pre_clean_vocals", "vocal_bleed" in merged_flags)),
            remix_strength=clamp_remix_strength(
                raw_mut.get("remix_strength"),
                default=clamp_remix_strength(current_remix_strength),
            ),
            retake_at_sec=_normalize_optional_sec(raw_mut.get("retake_at_sec", weak_sec)),
            chain_mrt3_role=_normalize_mrt3_role(raw_mut.get("chain_mrt3_role")),
            prompt_addendum=str(raw_mut.get("prompt_addendum") or "").strip(),
        )
        verdict = str(parsed.get("harsh_verdict") or "").strip() or (
            f"{'PASS' if passed else 'KILL'} ({overall:.2f}/{threshold:.1f})"
        )

        return AdversarialCritique(
            groove_pocket=groove,
            transformation_originality=orig,
            mix_artifact_audit=mix_audit,
            arrangement_energy_arc=arc,
            weak_section_start_sec=weak_sec,
            dj_playability=dj_play,
            overall_score=overall,
            pass_threshold=threshold,
            passed=passed,
            hard_red_flags=tuple(merged_flags),
            harsh_verdict=verdict,
            mutations=mutations,
            scorer_source="gemini_3_5_flash_lite",
            model_used=model,
            diagnostics={
                **dsp_audit,
                "clap2_anchor_sim": clap2_anchor_sim,
                "dsp_bpm": resolved_dsp.bpm,
                "dsp_lufs": resolved_dsp.integrated_lufs,
                "dsp_true_peak_dbtp": resolved_dsp.true_peak_dbtp,
                "dsp_crest_factor_db": resolved_dsp.crest_factor_db,
                "dsp_sub_mono_120hz": resolved_dsp.sub_mono_correlation_120hz,
            },
        )
    except Exception as exc:
        return _evaluate_deterministic_offline(
            candidate_audio_path,
            dsp_report=resolved_dsp,
            target_genre=target_genre,
            clap2_anchor_sim=clap2_anchor_sim,
            current_remix_strength=current_remix_strength,
            profile=resolved_profile,
            pass_threshold=threshold,
            fallback_note=f"gemini_critic_fallback:{type(exc).__name__}",
        )
