"""Deterministic Dec 2026 baseline seed for the 7 Audio-swarm Silent-Release Radar categories.

Composite formula:
    Composite = 0.40 * Q + 0.25 * L4 + 0.20 * Lic + 0.15 * Vel

License & upgrade policy:
- Commercial Upgrade Trigger requires:
  delta >= 3.0 vs incumbent (or designated commercial breakthrough),
  license_score >= 72,
  l4_fit_score >= 80,
  AND strictly NOT CC-BY-NC / non-commercial.
- Non-commercial models (`Meta DeFormer-M`, `MuScriptor`, `YuE2`) are always flagged
  `CC-BY-NC` / `PRIVATE_DJ_PREP_ONLY` and can NEVER become commercial `UPGRADE_TRIGGER` winners.

CLI:
    python -m packages.radar_agent.seed_baseline --format d1-sql
    python -m packages.radar_agent.seed_baseline --format neon-sql
    python -m packages.radar_agent.seed_baseline --format json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

RadarCategory = Literal[
    "Full-Song Gen",
    "Stem Sep",
    "Live / Layer",
    "Inpaint / Edit",
    "Mix / Master",
    "MIR / Critic",
    "Symbolic / MIDI",
]

RADAR_CATEGORIES: tuple[RadarCategory, ...] = (
    "Full-Song Gen",
    "Stem Sep",
    "Live / Layer",
    "Inpaint / Edit",
    "Mix / Master",
    "MIR / Critic",
    "Symbolic / MIDI",
)

UPGRADE_MIN_DELTA = 3.0
UPGRADE_MIN_LICENSE_SCORE = 72.0
UPGRADE_MIN_L4_FIT_SCORE = 80.0
BASELINE_SEED_UTC = "2026-12-20T00:00:00Z"


def compute_composite_score(
    *,
    quality_score: float,
    l4_fit_score: float,
    license_score: float,
    velocity_score: float,
) -> float:
    """Compute weighted radar composite score: 0.40 Q + 0.25 L4 + 0.20 Lic + 0.15 Vel."""
    raw = (
        0.40 * float(quality_score)
        + 0.25 * float(l4_fit_score)
        + 0.20 * float(license_score)
        + 0.15 * float(velocity_score)
    )
    return round(max(0.0, min(100.0, raw)), 2)


def is_noncommercial_license(license_str: str) -> bool:
    """Return True if a license string denotes non-commercial / CC-BY-NC / academic-only terms."""
    lower = license_str.strip().lower()
    return any(
        marker in lower
        for marker in (
            "cc-by-nc",
            "cc by-nc",
            "non-commercial",
            "noncommercial",
            "nc-4.0",
            "nc-sa",
            "nc-nd",
            "research-only",
            "academic-only",
            "academic-research-only",
            "academic only",
        )
    )


def evaluate_upgrade_status(
    *,
    composite_score: float,
    incumbent_composite: float,
    license_str: str,
    license_score: float,
    l4_fit_score: float,
    is_incumbent: bool = False,
) -> tuple[str, bool, bool]:
    """Return ``(status_badge, commercial_allowed, upgrade_triggered)``.

    Non-commercial (`CC-BY-NC`) models are ALWAYS blocked from `UPGRADE_TRIGGER` and stamped
    `PRIVATE_DJ_PREP_ONLY`.
    """
    noncommercial = is_noncommercial_license(license_str)
    if noncommercial:
        return ("PRIVATE_DJ_PREP_ONLY", False, False)

    if is_incumbent:
        return ("INCUMBENT", True, False)

    delta = round(composite_score - incumbent_composite, 2)
    if (
        delta >= UPGRADE_MIN_DELTA
        and license_score >= UPGRADE_MIN_LICENSE_SCORE
        and l4_fit_score >= UPGRADE_MIN_L4_FIT_SCORE
    ):
        return ("UPGRADE_TRIGGER", True, True)

    return ("TRACKED", True, False)


@dataclass(frozen=True)
class RadarBaselineModel:
    """Verified December 2026 Audio-swarm baseline radar entry."""

    entity_id: str
    category: RadarCategory
    model_name: str
    org_or_author: str
    source_url: str
    repo_url: str
    license: str
    quality_score: float
    l4_fit_score: float
    license_score: float
    velocity_score: float
    vram_gb: float
    sample_rate_hz: int
    is_incumbent: bool = False
    is_silent_weight: bool = False
    dataset_license_notice: str = ""
    summary: str = ""

    @property
    def is_noncommercial(self) -> bool:
        return is_noncommercial_license(self.license)

    @property
    def composite_score(self) -> float:
        return compute_composite_score(
            quality_score=self.quality_score,
            l4_fit_score=self.l4_fit_score,
            license_score=self.license_score,
            velocity_score=self.velocity_score,
        )


BASELINE_MODELS: tuple[RadarBaselineModel, ...] = (
    # 1. Full-Song Gen
    RadarBaselineModel(
        entity_id="hf:ACE-Music/acestep-v15-xl-turbo",
        category="Full-Song Gen",
        model_name="ACE-Step 1.5 XL Turbo",
        org_or_author="ACE-Music",
        source_url="https://huggingface.co/ACE-Music/acestep-v15-xl-turbo",
        repo_url="https://github.com/ace-step/ACE-Step-1.5",
        license="MIT",
        quality_score=91.0,
        l4_fit_score=94.0,
        license_score=100.0,
        velocity_score=92.0,
        vram_gb=11.5,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="Production incumbent 48 kHz LoKr/cover synthesis with SCAPs 3-block conditioning.",
    ),
    RadarBaselineModel(
        entity_id="hf:ACE-Music/acestep-v15-xl-sft",
        category="Full-Song Gen",
        model_name="ACE-Step 1.5 XL-SFT (50-Step CFG)",
        org_or_author="ACE-Music",
        source_url="https://huggingface.co/ACE-Music/acestep-v15-xl-sft",
        repo_url="https://github.com/ACE-Music/ACE-Step-1.5",
        license="MIT",
        quality_score=94.5,
        l4_fit_score=93.0,
        license_score=100.0,
        velocity_score=93.0,
        vram_gb=12.0,
        sample_rate_hz=48000,
        summary=(
            "Non-distilled 4B XL DiT with 36-50 step CFG + APG guidance eliminating 8-step "
            "turbo metallic shimmer on hi-hats and transients."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:ACE-Music/ACE-Music-V1-Flash",
        category="Full-Song Gen",
        model_name="ACE-Music V1 Flash",
        org_or_author="ACE-Music",
        source_url="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash",
        repo_url="https://github.com/ACE-Music/ACE-Music-V1-Flash",
        license="Apache-2.0-Code / ACE-Music-Community-500K",
        quality_score=95.0,
        l4_fit_score=96.0,
        license_score=84.0,
        velocity_score=96.0,
        vram_gb=8.0,
        sample_rate_hz=48000,
        dataset_license_notice=(
            "Code Apache-2.0; weights under ACE Music v1 Flash Community License Agreement "
            "(commercial use allowed under $500,000/yr gross revenue; client outputs permitted; "
            "hosted music-gen SaaS/API and AI distillation prohibited; --sheetsage2 and "
            "--audio-encoder extras are non-commercial/personal only)."
        ),
        summary=(
            "Looped Qwen3.5 2B + DSpark + 2B DiT 48 kHz full-song generator "
            "(#1 open-weight WildSongBench 6.582, beats YuE2)."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:laion/Humaneness-Jukebox-1.2",
        category="Full-Song Gen",
        model_name="LAION Humaneness Jukebox 1.2",
        org_or_author="LAION",
        source_url="https://huggingface.co/laion/Humaneness-Jukebox-1.2",
        repo_url="https://huggingface.co/laion/Humaneness-Jukebox-1.2",
        license="MITNC-1.1",
        quality_score=96.0,
        l4_fit_score=93.0,
        license_score=76.0,
        velocity_score=96.0,
        vram_gb=11.5,
        sample_rate_hz=48000,
        is_silent_weight=True,
        dataset_license_notice=(
            "MITNC-1.1 (MIT for individuals/research/orgs <$1M revenue; check terms above $1M)."
        ),
        summary=(
            "MixGRPO 4.17B DiT + On-Policy DPO 4.2B 5-Hz LM compatible with ACE-Step 1.5 XL "
            "with APG Negative CFG support."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:m-a-p/YuE2",
        category="Full-Song Gen",
        model_name="YuE2",
        org_or_author="M-A-P",
        source_url="https://huggingface.co/m-a-p/YuE2",
        repo_url="https://github.com/multimodal-art-projection/YuE",
        license="CC-BY-NC-4.0",
        quality_score=94.5,
        l4_fit_score=74.0,
        license_score=20.0,
        velocity_score=95.0,
        vram_gb=22.0,
        sample_rate_hz=44100,
        summary="High musicality full-song model quarantined for CC-BY-NC non-commercial terms.",
    ),
    # 2. Stem Sep
    RadarBaselineModel(
        entity_id="hf:facebook/stem-fission",
        category="Stem Sep",
        model_name="Stem Fission (v1-Large / Dereverb)",
        org_or_author="Meta Platforms FAIR",
        source_url="https://huggingface.co/facebook/stem-fission",
        repo_url="https://github.com/facebookresearch/stem-fission",
        license="MIT",
        quality_score=98.5,
        l4_fit_score=95.0,
        license_score=98.0,
        velocity_score=96.0,
        vram_gb=7.0,
        sample_rate_hz=48000,
        is_silent_weight=True,
        dataset_license_notice=(
            "Code, separator weights, and PupuM2D encoder weights under MIT license; "
            "paper reports 14.97 dB avg cSDR on MUSDB18-HQ (14.48 dB joint museval; "
            "blind listening 3.89/5.0 vocals)."
        ),
        summary=(
            "PupuM2D-conditioned 4-stem + vocal dereverb separator (7 GB bf16 VRAM) "
            "outperforming SubRoformer (+3.38 dB cSDR) with MIT code and weights."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:AlbyteECO/SubRoformer-Eco",
        category="Stem Sep",
        model_name="SubRoformer-Eco (Ramen, 0.92 GB)",
        org_or_author="AlbyteECO",
        source_url="https://huggingface.co/AlbyteECO/SubRoformer-Eco",
        repo_url="https://huggingface.co/AlbyteECO/SubRoformer-Eco",
        license="MIT",
        quality_score=95.5,
        l4_fit_score=98.0,
        license_score=84.0,
        velocity_score=93.0,
        vram_gb=0.92,
        sample_rate_hz=48000,
        is_silent_weight=True,
        dataset_license_notice=(
            "Code/weights MIT; fine-tuned strictly on CC-BY-4.0 datasets (VocalSet, GuitarSet, "
            "CSTR VCTK, Slakh2100). Inherits upstream archimickey/SubRoformer base weights "
            "pretrained on MUSDB18-HQ (+ internal tracks) — review upstream dataset terms before "
            "commercial release. Not yet benchmarked on MUSDB18-HQ test set."
        ),
        summary=(
            "Low-VRAM (0.92 GB, 187.59 MB FP16 ONNX, RTF 0.127) Ramen Model Soup fine-tune of "
            "SubRoformer-B beating Base 12/0/0 (+4.69 dB Vocals, +2.09 dB 4-stem on CC-BY-4.0 "
            "suite; opt-in behind Meta Stem Fission #1)."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:archimickey/SubRoformer",
        category="Stem Sep",
        model_name="SubRoformer 48k",
        org_or_author="archimickey",
        source_url="https://huggingface.co/archimickey/SubRoformer",
        repo_url="https://github.com/archimickey/SubRoformer",
        license="MIT",
        quality_score=94.5,
        l4_fit_score=93.0,
        license_score=84.0,
        velocity_score=92.0,
        vram_gb=7.5,
        sample_rate_hz=48000,
        is_silent_weight=True,
        dataset_license_notice=(
            "Code/weights under MIT; trained on MUSDB18-HQ upstream research dataset — "
            "review MUSDB18-HQ dataset terms before commercial release."
        ),
        summary="Single-pass native 48 kHz 4-stem separation outperforming two-pass BS-RoFormer.",
    ),
    RadarBaselineModel(
        entity_id="hf:Audio-swarm/BS-RoFormer-HTDemucs-FT",
        category="Stem Sep",
        model_name="BS-RoFormer + HTDemucs FT",
        org_or_author="viperx / Meta",
        source_url="https://huggingface.co/facebook/htdemucs",
        repo_url="https://github.com/nomadkaraoke/python-audio-separator",
        license="MIT",
        quality_score=89.0,
        l4_fit_score=86.0,
        license_score=85.0,
        velocity_score=76.0,
        vram_gb=6.5,
        sample_rate_hz=44100,
        is_incumbent=True,
        summary="Incumbent two-stage vocal/4-stem separation stack (44.1 kHz resampled).",
    ),
    RadarBaselineModel(
        entity_id="hf:facebook/DeFormer-M",
        category="Stem Sep",
        model_name="Meta DeFormer-M",
        org_or_author="Meta FAIR",
        source_url="https://huggingface.co/facebook/DeFormer",
        repo_url="https://github.com/facebookresearch/DeFormer",
        license="CC-BY-NC-4.0",
        quality_score=96.0,
        l4_fit_score=84.0,
        license_score=18.0,
        velocity_score=94.0,
        vram_gb=14.0,
        sample_rate_hz=48000,
        summary="12-stem fine-grained separation; strictly quarantined for private DJ prep only.",
    ),
    # 3. Live / Layer
    RadarBaselineModel(
        entity_id="hf:google/magenta-realtime-3",
        category="Live / Layer",
        model_name="Magenta RT3",
        org_or_author="Google DeepMind",
        source_url="https://huggingface.co/google/magenta-realtime",
        repo_url="https://github.com/magenta/magenta-realtime",
        license="Apache-2.0",
        quality_score=90.5,
        l4_fit_score=91.0,
        license_score=98.0,
        velocity_score=90.0,
        vram_gb=12.0,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="Phase-locked stem layering & harmonic/rhythm mirror conditioning on Modal L4.",
    ),
    RadarBaselineModel(
        entity_id="hf:lyria/lyria-4-flow-music",
        category="Live / Layer",
        model_name="Lyria 4 (Flow Music Ref)",
        org_or_author="Google DeepMind",
        source_url="https://www.flowmusic.app/ShowSolar70",
        repo_url="https://deepmind.google/technologies/lyria/",
        license="Proprietary-API",
        quality_score=95.0,
        l4_fit_score=45.0,
        license_score=60.0,
        velocity_score=92.0,
        vram_gb=0.0,
        sample_rate_hz=48000,
        summary=(
            "48 kHz up to 5-min audio reference & stem edits via Flow Music (external workflow)."
        ),
    ),
    # 4. Inpaint / Edit
    RadarBaselineModel(
        entity_id="hf:woongzip1/universr-audio",
        category="Inpaint / Edit",
        model_name="UniverSR 48k (Full-Mix Restore)",
        org_or_author="woongzip1",
        source_url="https://huggingface.co/woongzip1/universr-audio",
        repo_url="https://huggingface.co/woongzip1/universr-audio",
        license="CC-BY-4.0",
        quality_score=94.0,
        l4_fit_score=96.0,
        license_score=92.0,
        velocity_score=91.0,
        vram_gb=1.8,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary=(
            "STFT Flow Matching full-mix 48 kHz audio super-resolution restoring muffled "
            "samples & low-bitrate rips prior to remixing."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:stabilityai/stable-audio-3-inpaint",
        category="Inpaint / Edit",
        model_name="Stable Audio 3 Inpaint",
        org_or_author="Stability AI",
        source_url="https://huggingface.co/stabilityai/stable-audio-open-1.0",
        repo_url="https://github.com/Stability-AI/stable-audio-tools",
        license="Stability-Community",
        quality_score=89.0,
        l4_fit_score=90.0,
        license_score=78.0,
        velocity_score=86.0,
        vram_gb=10.5,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="Bar-accurate masked section fill & transition bridge editing on L4.",
    ),
    RadarBaselineModel(
        entity_id="hf:ysharma3501/LavaSR",
        category="Inpaint / Edit",
        model_name="LavaSR v2 (Vocal Restore)",
        org_or_author="ysharma3501",
        source_url="https://huggingface.co/ysharma3501/LavaSR",
        repo_url="https://github.com/ysharma3501/LavaSR",
        license="Apache-2.0",
        quality_score=90.5,
        l4_fit_score=99.0,
        license_score=100.0,
        velocity_score=85.0,
        vram_gb=0.45,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary="<500 MB VRAM Apache-2.0 48 kHz vocal stem restoration (isolated vocals only).",
    ),
    RadarBaselineModel(
        entity_id="arxiv:2612.35949",
        category="Inpaint / Edit",
        model_name="MusicMorpher (Style-Token Morphing Watchlist)",
        org_or_author="Adobe Research / UIUC",
        source_url="https://arxiv.org/abs/2612.35949",
        repo_url="https://music-morpher.github.io/",
        license="Research-Paper-Weights-Pending",
        quality_score=93.0,
        l4_fit_score=65.0,
        license_score=75.0,
        velocity_score=92.0,
        vram_gb=10.0,
        sample_rate_hz=48000,
        summary=(
            "Continuous style-token morphing via modulation (weights pending); its key "
            "tempo/beat-aligned reference conditioning insight is already live via R3 grid lock."
        ),
    ),
    # 5. Mix / Master
    RadarBaselineModel(
        entity_id="hf:barry-mir/stemfx",
        category="Mix / Master",
        model_name="StemFX + MultiAFx",
        org_or_author="barry-mir",
        source_url="https://huggingface.co/barry-mir/stemfx",
        repo_url="https://github.com/barry-mir/stemfx",
        license="Apache-2.0",
        quality_score=93.5,
        l4_fit_score=95.0,
        license_score=96.0,
        velocity_score=90.0,
        vram_gb=3.2,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary="Per-stem mixing FX embedding transfer across drums/bass/vocals/other pre-master.",
    ),
    RadarBaselineModel(
        entity_id="arxiv:2612.37037",
        category="Mix / Master",
        model_name="Prism (DPO Mastering Watchlist)",
        org_or_author="Prism Authors",
        source_url="https://arxiv.org/abs/2612.37037",
        repo_url="https://arxiv.org/abs/2612.37037",
        license="CC-BY-4.0-Paper-Weights-Pending",
        quality_score=95.0,
        l4_fit_score=70.0,
        license_score=85.0,
        velocity_score=94.0,
        vram_gb=12.0,
        sample_rate_hz=48000,
        summary=(
            "DPO degradation-chain neural mastering preserving already-good masters (0.98 vs "
            "SonicMaster 0.82); tracked on watchlist until weights release."
        ),
    ),
    RadarBaselineModel(
        entity_id="gh:sergree/matchering",
        category="Mix / Master",
        model_name="Matchering 2.0 + Club M/S",
        org_or_author="sergree / Audio-swarm",
        source_url="https://github.com/sergree/matchering",
        repo_url="https://github.com/sergree/matchering",
        license="GPL-3.0-or-MIT-DSP",
        quality_score=86.5,
        l4_fit_score=96.0,
        license_score=82.0,
        velocity_score=74.0,
        vram_gb=0.0,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="Incumbent CPU EQ/RMS transfer + 28 Hz LR4 HPF + <130 Hz mono + -1.0 dBTP limiter.",
    ),
    # 6. MIR / Critic
    RadarBaselineModel(
        entity_id="hf:laion/clap2m-497-subgenre-aesthetics",
        category="MIR / Critic",
        model_name="LAION CLAP2-M 497-Subgenre Aesthetics",
        org_or_author="LAION",
        source_url="https://huggingface.co/laion/clap2m-497-subgenre-aesthetics",
        repo_url="https://huggingface.co/laion/clap2m-497-subgenre-aesthetics",
        license="CC-BY-4.0",
        quality_score=95.5,
        l4_fit_score=96.0,
        license_score=92.0,
        velocity_score=95.0,
        vram_gb=2.2,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary=(
            "497 subgenre-conditional music aesthetics & club quality reward head "
            "eliminating genre bias during Best-of-N reranking."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:laion/CLAP2-L",
        category="MIR / Critic",
        model_name="CLAP2-L",
        org_or_author="LAION",
        source_url="https://projects.laion.ai/clap2",
        repo_url="https://github.com/LAION-AI/CLAP",
        license="Apache-2.0",
        quality_score=94.0,
        l4_fit_score=95.0,
        license_score=98.0,
        velocity_score=93.0,
        vram_gb=2.8,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary="48 kHz dual-encoder audio-text & anchor similarity critic catching timid remixes.",
    ),
    RadarBaselineModel(
        entity_id="hf:TuneJury/tunejury-clap2-b1l",
        category="MIR / Critic",
        model_name="TuneJury CLAP2-L Head (B1L)",
        org_or_author="TuneJury / CMU",
        source_url="https://huggingface.co/TuneJury/tunejury",
        repo_url="https://github.com/yonghyunk1m/TuneJury",
        license="Apache-2.0",
        quality_score=94.5,
        l4_fit_score=99.0,
        license_score=90.0,
        velocity_score=94.0,
        vram_gb=0.05,
        sample_rate_hz=48000,
        is_silent_weight=True,
        dataset_license_notice=(
            "B1L_clap2_large_audio_only.pt head & CLAP2-Large encoder are Apache-2.0; training "
            "preference pairs include SongEval (CC-BY-NC-SA) — used strictly for critic ranking."
        ),
        summary=(
            "2.8M-param (<12 MB) human-preference MLP running on existing CLAP2-L embeddings "
            "at $0 extra VRAM (0.750 CMI-Pref / 0.733 MusicEval SRCC)."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:facebook/audiobox-aesthetics",
        category="MIR / Critic",
        model_name="Audiobox Aesthetics",
        org_or_author="Meta FAIR",
        source_url="https://huggingface.co/facebook/audiobox-aesthetics",
        repo_url="https://github.com/facebookresearch/audiobox-aesthetics",
        license="CC-BY-4.0",
        quality_score=91.5,
        l4_fit_score=94.0,
        license_score=88.0,
        velocity_score=88.0,
        vram_gb=2.0,
        sample_rate_hz=48000,
        summary=(
            "Commercial-safe CC-BY 4.0 CE/CU/PC/PQ aesthetic axis scorer for adversarial critic."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:laion/CLAP-v1-Base",
        category="MIR / Critic",
        model_name="CLAP v1 Base + BeatThis",
        org_or_author="LAION / CPJKU",
        source_url="https://github.com/LAION-AI/CLAP",
        repo_url="https://github.com/CPJKU/beat_this",
        license="MIT",
        quality_score=84.0,
        l4_fit_score=95.0,
        license_score=98.0,
        velocity_score=74.0,
        vram_gb=1.8,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="Incumbent Gate 2 audio-text similarity baseline prior to CLAP2-L upgrade.",
    ),
    RadarBaselineModel(
        entity_id="hf:inclusionAI/GroovaScore",
        category="MIR / Critic",
        model_name="GroovaScore (Ant Group)",
        org_or_author="Ant Group / inclusionAI",
        source_url="https://arxiv.org/abs/2612.11348",
        repo_url="https://arxiv.org/abs/2612.11348",
        license="Academic-Research-Only / CC-BY-NC",
        quality_score=94.0,
        l4_fit_score=86.0,
        license_score=15.0,
        velocity_score=92.0,
        vram_gb=8.0,
        sample_rate_hz=48000,
        summary=(
            "Vocal/instrumental disentangled critic blocked for Academic-Research-Only license; "
            "rubric split methodology adopted cleanly in adversarial_critic.py."
        ),
    ),
    RadarBaselineModel(
        entity_id="hf:zhudi2825/MuQ-Eval-A1",
        category="MIR / Critic",
        model_name="MuQ-Eval (OpenMuQ-310M)",
        org_or_author="dgtql / MuQ-Eval",
        source_url="https://huggingface.co/zhudi2825/MuQ-Eval-A1",
        repo_url="https://github.com/dgtql/MuQ-Eval",
        license="MIT-Head / CC-BY-NC-4.0-Encoder",
        quality_score=93.5,
        l4_fit_score=90.0,
        license_score=18.0,
        velocity_score=88.0,
        vram_gb=2.5,
        sample_rate_hz=24000,
        summary=(
            "Per-sample MOS head (0.957 system SRCC) quarantined from commercial paths because "
            "frozen OpenMuQ/MuQ-large-msd-iter backbone is CC-BY-NC-4.0."
        ),
    ),
    # 7. Symbolic / MIDI
    RadarBaselineModel(
        entity_id="hf:kobimusic/dettato",
        category="Symbolic / MIDI",
        model_name="Dettato (Multi-Track Audio-to-MIDI)",
        org_or_author="Kobi Music",
        source_url="https://huggingface.co/kobimusic/dettato",
        repo_url="https://huggingface.co/kobimusic/dettato",
        license="Apache-2.0",
        quality_score=94.5,
        l4_fit_score=100.0,
        license_score=100.0,
        velocity_score=94.0,
        vram_gb=0.0,
        sample_rate_hz=48000,
        is_silent_weight=True,
        summary=(
            "15.3M CPU-capable Apache-2.0 multi-track Audio-to-MIDI preserving unquantized "
            "swing/micro-timing with onset confidence filtering."
        ),
    ),
    RadarBaselineModel(
        entity_id="gh:boolybmc/music-skill-cpu",
        category="Symbolic / MIDI",
        model_name="Symbolic Music Skill (CPU)",
        org_or_author="Audio-swarm",
        source_url="https://github.com/boolybmc/Audio-swarm",
        repo_url="https://github.com/boolybmc/Audio-swarm",
        license="MIT",
        quality_score=83.0,
        l4_fit_score=100.0,
        license_score=100.0,
        velocity_score=80.0,
        vram_gb=0.0,
        sample_rate_hz=48000,
        is_incumbent=True,
        summary="$0 GPU symbolic arrangement + multi-track MIDI & stem generator.",
    ),
    RadarBaselineModel(
        entity_id="hf:muscriptor/MuScriptor",
        category="Symbolic / MIDI",
        model_name="MuScriptor",
        org_or_author="MuScriptor Team",
        source_url="https://huggingface.co/muscriptor/MuScriptor",
        repo_url="https://github.com/muscriptor/MuScriptor",
        license="CC-BY-NC-4.0",
        quality_score=93.5,
        l4_fit_score=86.0,
        license_score=18.0,
        velocity_score=91.0,
        vram_gb=6.0,
        sample_rate_hz=48000,
        summary=(
            "High-accuracy Audio-to-MIDI transcription; quarantined CC-BY-NC private prep only."
        ),
    ),
)


def _sql_quote(value: str | None) -> str:
    if value is None:
        return "NULL"
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def build_baseline_payload(
    models: Sequence[RadarBaselineModel] = BASELINE_MODELS,
    *,
    seeded_utc: str = BASELINE_SEED_UTC,
) -> dict[str, Any]:
    """Compute ranked 7-category leaderboard rows and upgrade flags deterministically."""
    incumbent_by_cat: dict[str, float] = {}
    for model in models:
        if model.is_incumbent:
            incumbent_by_cat[model.category] = model.composite_score

    by_category: dict[str, list[RadarBaselineModel]] = {cat: [] for cat in RADAR_CATEGORIES}
    for model in models:
        by_category[model.category].append(model)

    ranked_rows: list[dict[str, Any]] = []
    for category in RADAR_CATEGORIES:
        cat_models = sorted(
            by_category[category],
            key=lambda m: (-m.composite_score, m.entity_id),
        )
        incumbent_score = incumbent_by_cat.get(category, 0.0)
        for idx, model in enumerate(cat_models, start=1):
            composite = model.composite_score
            status_badge, commercial_allowed, upgrade_triggered = evaluate_upgrade_status(
                composite_score=composite,
                incumbent_composite=incumbent_score,
                license_str=model.license,
                license_score=model.license_score,
                l4_fit_score=model.l4_fit_score,
                is_incumbent=model.is_incumbent,
            )
            delta_vs_incumbent = round(composite - incumbent_score, 2)
            ranked_rows.append(
                {
                    "entity_id": model.entity_id,
                    "category": category,
                    "rank_current": idx,
                    "rank_prev": idx,
                    "rank_delta": 0,
                    "model_name": model.model_name,
                    "org_or_author": model.org_or_author,
                    "source_url": model.source_url,
                    "repo_url": model.repo_url,
                    "license": model.license,
                    "is_noncommercial": model.is_noncommercial,
                    "commercial_allowed": commercial_allowed,
                    "upgrade_triggered": upgrade_triggered,
                    "is_incumbent": model.is_incumbent,
                    "is_silent_weight": model.is_silent_weight,
                    "status_badge": status_badge,
                    "quality_score": model.quality_score,
                    "l4_fit_score": model.l4_fit_score,
                    "license_score": model.license_score,
                    "velocity_score": model.velocity_score,
                    "composite_score": composite,
                    "delta_vs_incumbent": delta_vs_incumbent,
                    "vram_gb": model.vram_gb,
                    "sample_rate_hz": model.sample_rate_hz,
                    "dataset_license_notice": model.dataset_license_notice,
                    "summary": model.summary,
                    "updated_utc": seeded_utc,
                }
            )

    return {
        "schema_version": "1.0",
        "seeded_utc": seeded_utc,
        "categories": list(RADAR_CATEGORIES),
        "formula": "Composite = 0.40 * Q + 0.25 * L4 + 0.20 * Lic + 0.15 * Vel",
        "upgrade_policy": {
            "min_delta": UPGRADE_MIN_DELTA,
            "min_license_score": UPGRADE_MIN_LICENSE_SCORE,
            "min_l4_fit_score": UPGRADE_MIN_L4_FIT_SCORE,
            "block_noncommercial": True,
        },
        "models": ranked_rows,
    }


def render_d1_seed_sql(
    models: Sequence[RadarBaselineModel] = BASELINE_MODELS,
    *,
    seeded_utc: str = BASELINE_SEED_UTC,
) -> str:
    """Render deterministic SQLite/D1 INSERT OR REPLACE statements for `leaderboard_live`."""
    payload = build_baseline_payload(models, seeded_utc=seeded_utc)
    lines = [
        "-- Deterministic Dec 2026 Audio-swarm Radar Baseline Seed for Cloudflare D1 (`RADAR_DB`)",
        f"-- Seeded UTC: {seeded_utc}",
    ]
    for row in payload["models"]:
        lines.append(
            "INSERT OR REPLACE INTO leaderboard_live ("
            "entity_id, category, rank_current, rank_prev, rank_delta, model_name, org_or_author, "
            "source_url, repo_url, license, is_noncommercial, commercial_allowed, "
            "upgrade_triggered, is_incumbent, is_silent_weight, status_badge, "
            "quality_score, l4_fit_score, license_score, velocity_score, composite_score, "
            "delta_vs_incumbent, vram_gb, sample_rate_hz, dataset_license_notice, summary, "
            "updated_utc"
            ") VALUES ("
            f"{_sql_quote(row['entity_id'])}, {_sql_quote(row['category'])}, "
            f"{row['rank_current']}, {row['rank_prev']}, {row['rank_delta']}, "
            f"{_sql_quote(row['model_name'])}, {_sql_quote(row['org_or_author'])}, "
            f"{_sql_quote(row['source_url'])}, {_sql_quote(row['repo_url'])}, "
            f"{_sql_quote(row['license'])}, {1 if row['is_noncommercial'] else 0}, "
            f"{1 if row['commercial_allowed'] else 0}, {1 if row['upgrade_triggered'] else 0}, "
            f"{1 if row['is_incumbent'] else 0}, {1 if row['is_silent_weight'] else 0}, "
            f"{_sql_quote(row['status_badge'])}, {row['quality_score']}, {row['l4_fit_score']}, "
            f"{row['license_score']}, {row['velocity_score']}, {row['composite_score']}, "
            f"{row['delta_vs_incumbent']}, {row['vram_gb']}, {row['sample_rate_hz']}, "
            f"{_sql_quote(row['dataset_license_notice'])}, {_sql_quote(row['summary'])}, "
            f"{_sql_quote(row['updated_utc'])});"
        )
    return "\n".join(lines) + "\n"


def render_neon_seed_sql(
    models: Sequence[RadarBaselineModel] = BASELINE_MODELS,
    *,
    seeded_utc: str = BASELINE_SEED_UTC,
) -> str:
    """Render idempotent PostgreSQL UPSERT statements for cold Neon `research_dossiers`."""
    payload = build_baseline_payload(models, seeded_utc=seeded_utc)
    lines = [
        "-- Deterministic Dec 2026 Audio-swarm Radar Baseline Seed for Cold Neon Postgres",
        f"-- Seeded UTC: {seeded_utc}",
    ]
    for row in payload["models"]:
        dossier_json = json.dumps(
            {
                "seeded_baseline": True,
                "delta_vs_incumbent": row["delta_vs_incumbent"],
                "is_incumbent": row["is_incumbent"],
            },
            sort_keys=True,
        )
        lines.append(
            "INSERT INTO research_dossiers ("
            "entity_id, category, model_name, org_or_author, source_url, repo_url, license, "
            "is_noncommercial, dataset_license_notice, quality_score, l4_fit_score, "
            "license_score, velocity_score, composite_score, status_badge, commercial_allowed, "
            "upgrade_triggered, is_silent_weight, vram_gb, sample_rate_hz, summary, dossier_json, "
            "updated_utc"
            ") VALUES ("
            f"{_sql_quote(row['entity_id'])}, {_sql_quote(row['category'])}, "
            f"{_sql_quote(row['model_name'])}, {_sql_quote(row['org_or_author'])}, "
            f"{_sql_quote(row['source_url'])}, {_sql_quote(row['repo_url'])}, "
            f"{_sql_quote(row['license'])}, {'TRUE' if row['is_noncommercial'] else 'FALSE'}, "
            f"{_sql_quote(row['dataset_license_notice'])}, {row['quality_score']}, "
            f"{row['l4_fit_score']}, {row['license_score']}, {row['velocity_score']}, "
            f"{row['composite_score']}, {_sql_quote(row['status_badge'])}, "
            f"{'TRUE' if row['commercial_allowed'] else 'FALSE'}, "
            f"{'TRUE' if row['upgrade_triggered'] else 'FALSE'}, "
            f"{'TRUE' if row['is_silent_weight'] else 'FALSE'}, "
            f"{row['vram_gb']}, {row['sample_rate_hz']}, {_sql_quote(row['summary'])}, "
            f"{_sql_quote(dossier_json)}::jsonb, {_sql_quote(row['updated_utc'])}::timestamptz"
            ") ON CONFLICT (entity_id) DO UPDATE SET "
            "quality_score = EXCLUDED.quality_score, "
            "l4_fit_score = EXCLUDED.l4_fit_score, "
            "license_score = EXCLUDED.license_score, "
            "velocity_score = EXCLUDED.velocity_score, "
            "composite_score = EXCLUDED.composite_score, "
            "status_badge = EXCLUDED.status_badge, "
            "commercial_allowed = EXCLUDED.commercial_allowed, "
            "upgrade_triggered = EXCLUDED.upgrade_triggered, "
            "updated_utc = EXCLUDED.updated_utc;"
        )
    return "\n".join(lines) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Emit deterministic Dec 2026 baseline seeds for Audio-swarm Radar."
    )
    parser.add_argument(
        "--format",
        choices=("json", "d1-sql", "neon-sql"),
        default="json",
        help="Output seed format (default: json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (prints to stdout if omitted).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.format == "d1-sql":
        rendered = render_d1_seed_sql()
    elif args.format == "neon-sql":
        rendered = render_neon_seed_sql()
    else:
        rendered = json.dumps(build_baseline_payload(), indent=2) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
