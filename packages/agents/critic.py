"""Calibrated 3-Gate Critic enforcing `config/compute_policy.yaml` thresholds & privacy."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml  # type: ignore[import-untyped]
from google import genai
from google.genai import types

from packages.contracts import CriticVerdict, DSPAnalysisReport, TargetGenre, TrackManifest

DEFAULT_COMPUTE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "compute_policy.yaml"
DEFAULT_GEMINI_AUDIO_CRITIC_MODEL = "gemini-3.5-flash-lite"
_MAX_GEMINI_INLINE_BYTES = 18 * 1024 * 1024


def resolve_gemini_audio_critic_model(env: Mapping[str, str] | None = None) -> str:
    """Resolve Gate 3 Gemini model from `GEMINI_MODEL` (default `gemini-3.5-flash-lite`)."""
    source = env if env is not None else os.environ
    return (source.get("GEMINI_MODEL") or "").strip() or DEFAULT_GEMINI_AUDIO_CRITIC_MODEL


@dataclass(frozen=True)
class CriticPolicy:
    """Thresholds and privacy gates loaded directly from `config/compute_policy.yaml`."""

    max_retries: int = 2
    min_sub_mono_corr_120hz: float = 0.85
    max_bpm_drift: float = 0.05
    max_true_peak_dbtp: float = -1.00
    min_crest_factor_db: float = 6.0
    clap2_model_id: str = "clap2-l"
    min_favorite_anchor_cosine: float = 0.78
    min_text_prompt_cosine: float = 0.42
    min_text_prompt_cosine_open_clip: float = 0.16
    allow_on_private_unreleased_audio: bool = False
    gemini_allowed_scope: tuple[str, ...] = (
        "arrangement_flow",
        "vocal_bleed",
        "harmonic_clash",
    )
    min_gemini_structure_score: float = 0.70


@runtime_checkable
class CLAP2Scorer(Protocol):
    """Injectable CLAP2-L audio-anchor and text-prompt similarity scorer."""

    def score(
        self,
        candidate_audio_path: Path,
        *,
        anchor_audio_path: Path | None,
        text_prompt: str,
        model_id: str,
    ) -> tuple[float, float]:
        """Return `(clap2_anchor_sim, clap2_text_sim)`."""
        ...


@runtime_checkable
class GeminiAudioCritic(Protocol):
    """Injectable Gemini audio structure critic (strictly skipped on private unreleased audio)."""

    def score_structure(
        self,
        candidate_audio_path: Path,
        *,
        allowed_scope: Sequence[str],
        target_genre: TargetGenre,
    ) -> tuple[float, str]:
        """Return `(gemini_structure_score, feedback_note)`."""
        ...


def _prepare_audio_bytes_for_gemini(candidate_audio_path: Path) -> tuple[bytes, str]:
    """Encode candidate audio into compact MP3 bytes (or fallback raw audio) under inline limits."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="gemini-critic-audio-"))
        try:
            preview_mp3 = tmp_dir / "critic_preview.mp3"
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(candidate_audio_path),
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
            )
            if proc.returncode == 0 and preview_mp3.is_file():
                data = preview_mp3.read_bytes()
                if 0 < len(data) <= _MAX_GEMINI_INLINE_BYTES:
                    return data, "audio/mpeg"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    raw_bytes = candidate_audio_path.read_bytes()
    suffix = candidate_audio_path.suffix.lower()
    mime_map = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".aiff": "audio/aiff",
        ".aif": "audio/aiff",
        ".flac": "audio/flac",
    }
    return raw_bytes[:_MAX_GEMINI_INLINE_BYTES], mime_map.get(suffix, "audio/wav")


class GoogleGenAIAudioCritic:
    """Live `google-genai` Gate 3 Audio Critic for arrangement flow, vocal bleed & harmonic clash.

    Strictly invoked ONLY when `manifest.is_private_unreleased` is `False`.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: Any = None,
        model: str | None = None,
    ) -> None:
        self._model = (
            model.strip()
            if isinstance(model, str) and model.strip()
            else resolve_gemini_audio_critic_model()
        )
        if client is not None:
            self._client = client
        else:
            resolved_key = (
                (api_key or "").strip()
                or (os.environ.get("GEMINI_API_KEY") or "").strip()
                or (os.environ.get("GOOGLE_API_KEY") or "").strip()
            )
            if not resolved_key:
                raise ValueError("GEMINI_API_KEY is required for live GoogleGenAIAudioCritic")
            self._client = genai.Client(api_key=resolved_key)

    @property
    def model(self) -> str:
        return self._model

    def score_structure(
        self,
        candidate_audio_path: Path,
        *,
        allowed_scope: Sequence[str],
        target_genre: TargetGenre,
    ) -> tuple[float, str]:
        """Evaluate candidate club audio via Gemini and return `(score_0_to_1, feedback)`."""
        if not candidate_audio_path.is_file():
            raise FileNotFoundError(f"Candidate audio not found: {candidate_audio_path}")

        scope_str = ", ".join(allowed_scope) if allowed_scope else "arrangement_flow"
        prompt = (
            f"You are an expert club mastering and DJ arrangement critic for '{target_genre}'. "
            "FIRST verify whether the audio is genuine, coherent music rather than broadband "
            "static, white noise, severe glitching, or collapsed silence. If the audio is static, "
            "white noise, or corrupt, immediately return structure_score=0.0 and begin feedback "
            "with 'STATIC/NOISE DETECTED:'. "
            f"Otherwise evaluate ONLY these dimensions: {scope_str}. "
            "Do NOT comment on loudness or sub-bass physics (handled by deterministic DSP). "
            "Return strict JSON with keys:\n"
            '- "structure_score": float in 0.0..1.0 (0.0 for static/noise; club readiness)\n'
            '- "feedback": concise 1-2 sentence actionable DJ/arrangement note.\n'
            "Return JSON only without markdown fences."
        )
        audio_bytes, mime_type = _prepare_audio_bytes_for_gemini(candidate_audio_path)
        contents = types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                types.Part.from_text(text=prompt),
            ],
        )
        response = self._client.models.generate_content(
            model=self._model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise RuntimeError("Gemini audio critic returned an empty response")

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise RuntimeError("Gemini audio critic response was not a JSON object")

        raw_score = float(parsed.get("structure_score", 0.75))
        clamped_score = round(max(0.0, min(1.0, raw_score)), 4)
        feedback = str(parsed.get("feedback") or "Gemini Gate 3 structure check completed.").strip()
        return clamped_score, feedback


def load_critic_policy(policy_path: Path | None = None) -> CriticPolicy:
    """Load all 3-Gate Critic thresholds and privacy flags from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    critic_cfg = raw.get("critic_gates", {})
    dsp_cfg = critic_cfg.get("dsp_hard_gates", {})
    clap_cfg = critic_cfg.get("clap2_gates", {})
    gemini_cfg = critic_cfg.get("gemini_audio_critic", {})

    scope = tuple(
        str(s)
        for s in gemini_cfg.get(
            "allowed_scope",
            ["arrangement_flow", "vocal_bleed", "harmonic_clash"],
        )
    )

    return CriticPolicy(
        max_retries=int(critic_cfg.get("max_retries", 2)),
        min_sub_mono_corr_120hz=float(dsp_cfg.get("min_sub_mono_corr_120hz", 0.85)),
        max_bpm_drift=float(dsp_cfg.get("max_bpm_drift", 0.05)),
        max_true_peak_dbtp=float(dsp_cfg.get("max_true_peak_dbtp", -1.00)),
        min_crest_factor_db=float(dsp_cfg.get("min_crest_factor_db", 6.0)),
        clap2_model_id=str(clap_cfg.get("model_id", "clap2-l")),
        min_favorite_anchor_cosine=float(clap_cfg.get("min_favorite_anchor_cosine", 0.78)),
        min_text_prompt_cosine=float(clap_cfg.get("min_text_prompt_cosine", 0.42)),
        min_text_prompt_cosine_open_clip=float(
            clap_cfg.get("min_text_prompt_cosine_open_clip", 0.16)
        ),
        allow_on_private_unreleased_audio=bool(
            gemini_cfg.get("allow_on_private_unreleased_audio", False)
        ),
        gemini_allowed_scope=scope,
    )


class CalibratedThreeGateCritic:
    """Evaluates synthesized club audio across DSP, CLAP2-L, and privacy-gated Gemini checks."""

    def __init__(
        self,
        *,
        clap2_scorer: CLAP2Scorer,
        gemini_critic: GeminiAudioCritic | None = None,
        policy: CriticPolicy | None = None,
        policy_path: Path | None = None,
    ) -> None:
        self._clap2 = clap2_scorer
        self._gemini = gemini_critic
        self._policy = policy if policy is not None else load_critic_policy(policy_path)

    @property
    def policy(self) -> CriticPolicy:
        return self._policy

    def evaluate(
        self,
        candidate_audio_path: Path,
        analysis: DSPAnalysisReport,
        manifest: TrackManifest,
        *,
        target_bpm: float,
        text_prompt: str,
        anchor_audio_path: Path | None = None,
    ) -> CriticVerdict:
        """Run all 3 critic gates and return a frozen `CriticVerdict`."""
        p = self._policy

        # Gate 1: Hard DSP Physics Gate
        dsp_failures: list[str] = []
        if analysis.sub_mono_correlation_120hz < p.min_sub_mono_corr_120hz:
            dsp_failures.append(
                f"sub_mono_correlation_120hz ({analysis.sub_mono_correlation_120hz:.4f}) "
                f"< {p.min_sub_mono_corr_120hz:.2f}"
            )

        # Wave 37: Guard against classic beat-tracker harmonic aliases (half/double-time and
        # 2/3x / 3/2x triplet-swing ratios common on 134-138 BPM Speed Garage / UKG tracks).
        safe_target = max(target_bpm, 1e-6)
        bpm_drift = min(
            abs((analysis.bpm * mult) - target_bpm) / safe_target
            for mult in (1.0, 2.0, 0.5, 1.5, 2.0 / 3.0)
        )
        if bpm_drift > p.max_bpm_drift:
            dsp_failures.append(
                f"bpm_drift ({bpm_drift:.4f}, got {analysis.bpm:.2f} vs {target_bpm:.2f}) "
                f"> {p.max_bpm_drift:.2f}"
            )

        if analysis.true_peak_dbtp > p.max_true_peak_dbtp:
            dsp_failures.append(
                f"true_peak_dbtp ({analysis.true_peak_dbtp:.3f}) > {p.max_true_peak_dbtp:.2f}"
            )

        if analysis.crest_factor_db < p.min_crest_factor_db:
            dsp_failures.append(
                f"crest_factor_db ({analysis.crest_factor_db:.3f}) < {p.min_crest_factor_db:.2f}"
            )

        if candidate_audio_path.is_file():
            from packages.mcp_dsp_analyzer import audit_audio_integrity

            integrity = audit_audio_integrity(candidate_audio_path)
            if not integrity.passed and integrity.failure_reasons != ("unreadable_or_empty_audio",):
                dsp_failures.append(
                    f"audio_integrity_failed ({', '.join(integrity.failure_reasons)})"
                )

        dsp_hard_pass = len(dsp_failures) == 0
        dsp_score = max(0.0, 1.0 - (0.25 * len(dsp_failures)))

        # Gate 2: CLAP2-L Similarity Gate
        clap2_anchor_sim, clap2_text_sim = self._clap2.score(
            candidate_audio_path,
            anchor_audio_path=anchor_audio_path,
            text_prompt=text_prompt,
            model_id=p.clap2_model_id,
        )
        clap2_mode = str(getattr(self._clap2, "last_mode", "") or "").strip().lower()
        is_real_open_clip = clap2_mode == "clap2_l_open_clip"
        effective_min_text = (
            p.min_text_prompt_cosine_open_clip if is_real_open_clip else p.min_text_prompt_cosine
        )
        clap_failures: list[str] = []
        if clap2_anchor_sim < p.min_favorite_anchor_cosine:
            clap_failures.append(
                f"clap2_anchor_sim ({clap2_anchor_sim:.3f}) < {p.min_favorite_anchor_cosine:.2f}"
            )
        if clap2_text_sim < effective_min_text:
            clap_failures.append(
                f"clap2_text_sim ({clap2_text_sim:.3f}) < {effective_min_text:.2f}"
            )
        clap2_pass = len(clap_failures) == 0

        # Gate 3: Privacy-Gated Gemini Audio Critic
        gemini_structure_score: float | None = None
        gemini_feedback = ""
        gemini_pass = True

        can_call_gemini = self._gemini is not None and (
            not manifest.is_private_unreleased or p.allow_on_private_unreleased_audio
        )
        if can_call_gemini and self._gemini is not None:
            gemini_structure_score, gemini_feedback = self._gemini.score_structure(
                candidate_audio_path,
                allowed_scope=p.gemini_allowed_scope,
                target_genre=manifest.target_genre,
            )
            gemini_pass = gemini_structure_score >= p.min_gemini_structure_score

        # Weighted composite score (calibrate real OpenCLIP text cosine 0.10..0.35 -> 0..1
        # for composite weighting only; keep raw verdict.clap2_text_sim untouched)
        text_sim_for_composite = (
            max(0.0, min(1.0, (clap2_text_sim - 0.10) / 0.25))
            if is_real_open_clip
            else clap2_text_sim
        )
        if gemini_structure_score is not None:
            composite_score = round(
                0.35 * dsp_score
                + 0.30 * clap2_anchor_sim
                + 0.20 * text_sim_for_composite
                + 0.15 * gemini_structure_score,
                4,
            )
        else:
            composite_score = round(
                0.40 * dsp_score + 0.35 * clap2_anchor_sim + 0.25 * text_sim_for_composite,
                4,
            )

        accepted = dsp_hard_pass and clap2_pass and gemini_pass

        feedback_parts: list[str] = []
        if dsp_failures:
            feedback_parts.append("DSP gate failures: " + "; ".join(dsp_failures))
        if clap_failures:
            feedback_parts.append("CLAP2 similarity below threshold: " + "; ".join(clap_failures))
        if gemini_feedback:
            feedback_parts.append(f"Gemini audio critic: {gemini_feedback}")
        if not feedback_parts:
            feedback_parts.append("All active critic gates passed; cleared for next stage.")

        return CriticVerdict(
            dsp_hard_pass=dsp_hard_pass,
            dsp_failures=dsp_failures,
            clap2_anchor_sim=round(clap2_anchor_sim, 4),
            clap2_text_sim=round(clap2_text_sim, 4),
            gemini_structure_score=(
                round(gemini_structure_score, 4) if gemini_structure_score is not None else None
            ),
            composite_score=composite_score,
            accepted=accepted,
            actionable_feedback=" | ".join(feedback_parts),
        )
