"""Calibrated 3-Gate Critic enforcing `config/compute_policy.yaml` thresholds & privacy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml  # type: ignore[import-untyped]

from packages.contracts import CriticVerdict, DSPAnalysisReport, TargetGenre, TrackManifest

DEFAULT_COMPUTE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "compute_policy.yaml"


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

        bpm_drift = abs(analysis.bpm - target_bpm) / max(target_bpm, 1e-6)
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

        dsp_hard_pass = len(dsp_failures) == 0
        dsp_score = max(0.0, 1.0 - (0.25 * len(dsp_failures)))

        # Gate 2: CLAP2-L Similarity Gate
        clap2_anchor_sim, clap2_text_sim = self._clap2.score(
            candidate_audio_path,
            anchor_audio_path=anchor_audio_path,
            text_prompt=text_prompt,
            model_id=p.clap2_model_id,
        )
        clap_failures: list[str] = []
        if clap2_anchor_sim < p.min_favorite_anchor_cosine:
            clap_failures.append(
                f"clap2_anchor_sim ({clap2_anchor_sim:.3f}) < {p.min_favorite_anchor_cosine:.2f}"
            )
        if clap2_text_sim < p.min_text_prompt_cosine:
            clap_failures.append(
                f"clap2_text_sim ({clap2_text_sim:.3f}) < {p.min_text_prompt_cosine:.2f}"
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

        # Weighted composite score
        if gemini_structure_score is not None:
            composite_score = round(
                0.35 * dsp_score
                + 0.30 * clap2_anchor_sim
                + 0.20 * clap2_text_sim
                + 0.15 * gemini_structure_score,
                4,
            )
        else:
            composite_score = round(
                0.40 * dsp_score + 0.35 * clap2_anchor_sim + 0.25 * clap2_text_sim,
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
