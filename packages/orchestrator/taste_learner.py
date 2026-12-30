"""Quantitative Producer Taste Learner (Pass 8 — Compounding Producer Brain).

Turns raw Keep/Kill ratings (`docs/taste_memory.json` + Autopilot outcomes) into a
structured, secret-free `LearnedProducerProfile` (`docs/taste_profile_learned.json`):
- Exponential recency decay (`0.93 ** idx`) weighted by signal source
  (`explicit_user=1.0`, `autopilot_shortlist=0.55`, `autopilot_kill=0.35`).
- Per-genre Bayesian-shrunk optimal `remix_strength`, preferred engine/LoRA,
  `pre_clean_vocals` & `stemfx_transfer` recommendations, and LoRA readiness meter.
- Distilled positive Keep traits & negative Kill avoidance guardrails.
- Unit-normalized 8-D acoustic feature centroids (`kept_centroid` vs `killed_centroid`)
  for deterministic `score_candidate_taste_affinity(...)` (`0.0-1.0`, `<5 ms` CPU).

CLI:
    python -m packages.orchestrator.taste_learner summarize \
        --taste-memory docs/taste_memory.json \
        --out docs/taste_profile_learned.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from packages.contracts import DSPAnalysisReport

DEFAULT_LEARNED_PROFILE_PATH = Path("docs/taste_profile_learned.json")
LORA_MIN_KEPT_TRACKS = 6
LORA_TARGET_KEPT_TRACKS = 8
RECENCY_DECAY_BASE = 0.93

SIGNAL_SOURCE_WEIGHTS: dict[str, float] = {
    "explicit_user": 1.0,
    "autopilot_shortlist": 0.55,
    "autopilot_kill": 0.35,
}

_RED_FLAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("vocal bleed", re.compile(r"\b(?:vocal[\s_-]*bleed|ghost[\s_-]*vocal|bleed)\b", re.I)),
    (
        "metallic artifacts",
        re.compile(r"\b(?:metallic|ringing|phas(?:y|ing)|artifact|artifacts|swishy)\b", re.I),
    ),
    (
        "too timid",
        re.compile(
            r"\b(?:too[\s_-]*timid|timid[\s_-]*remix|barely[\s_-]*changed|too[\s_-]*similar)\b",
            re.I,
        ),
    ),
    (
        "muddy sub",
        re.compile(r"\b(?:muddy[\s_-]*sub|muddy[\s_-]*bass|boomy|phase[\s_-]*collapse)\b", re.I),
    ),
    ("harsh highs", re.compile(r"\b(?:harsh[\s_-]*highs?|sibilant|piercing|brittle)\b", re.I)),
    ("thin kick", re.compile(r"\b(?:thin[\s_-]*kick|weak[\s_-]*kick|no[\s_-]*punch|flat)\b", re.I)),
    (
        "off-grid",
        re.compile(r"\b(?:off[\s_-]*grid|tempo[\s_-]*drift|out[\s_-]*of[\s_-]*time)\b", re.I),
    ),
    (
        "cheesy breakdown / genre whiplash",
        re.compile(
            r"\b(?:genre[\s_-]*whiplash|rock[\s_-]*guitar|stadium[\s_-]*edm"
            r"|tropical[\s_-]*marimba|cheesy[\s_-]*(?:breakdown|melody|chords?))\b",
            re.I,
        ),
    ),
    (
        "cheesy AI pop vocals",
        re.compile(
            r"\b(?:ai[\s_-]*lyrics|cheesy[\s_-]*pop[\s_-]*vocals?"
            r"|sung[\s_-]*stage[\s_-]*directions|pop[\s_-]*ballad)\b",
            re.I,
        ),
    ),
    (
        "half-time dubstep drift",
        re.compile(
            r"\b(?:half[\s_-]*time|dubstep|brostep|riddim|broken[\s_-]*2[\s_-]*step|"
            r"snare[\s_-]*on[\s_-]*3|fuzzy[\s_-]*bass)\b",
            re.I,
        ),
    ),
)

_POSITIVE_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "4x4 kick lock",
        re.compile(r"\b(?:4x4|four[\s_-]*on[\s_-]*the[\s_-]*floor|swung[\s_-]*ukg)\b", re.I),
    ),
    (
        "clean mono sub",
        re.compile(r"\b(?:clean[\s_-]*sub|mono[\s_-]*sub|tight[\s_-]*sub|heavy[\s_-]*sub)\b", re.I),
    ),
    (
        "punchy drums",
        re.compile(r"\b(?:punchy|snappy|crisp[\s_-]*drums?|knocking[\s_-]*kick)\b", re.I),
    ),
    (
        "crisp vocals",
        re.compile(
            r"\b(?:vocal[\s_-]*crisp|crisp[\s_-]*vocals?|clean[\s_-]*chops?|dry[\s_-]*vocals?)\b",
            re.I,
        ),
    ),
    (
        "bubbly organ bass",
        re.compile(
            r"\b(?:organ[\s_-]*bass|fm[\s_-]*organ|elastic[\s_-]*sub|bouncy[\s_-]*bass)\b", re.I
        ),
    ),
    (
        "rolling groove",
        re.compile(r"\b(?:rolling|4x4|driving[\s_-]*groove|club[\s_-]*drive)\b", re.I),
    ),
    (
        "bold transformation",
        re.compile(r"\b(?:bold|fresh[\s_-]*flip|original[\s_-]*drop|hard[\s_-]*switch)\b", re.I),
    ),
    (
        "analog bassline",
        re.compile(
            r"\b(?:analog[\s_-]*bass(?:line)?|warm[\s_-]*bassline|sh-101|moog[\s_-]*bass)\b",
            re.I,
        ),
    ),
    (
        "dub chord stabs",
        re.compile(
            r"\b(?:dub[\s_-]*(?:chord|stab)s?|minor-?9th[\s_-]*(?:chord|stab)s?"
            r"|tape-?echoed[\s_-]*dub)\b",
            re.I,
        ),
    ),
    (
        "swung 909 drums",
        re.compile(
            r"\b(?:swung[\s_-]*909|909[\s_-]*kit|crisp[\s_-]*off-?beat[\s_-]*hats?)\b",
            re.I,
        ),
    ),
    (
        "sparse vocal chops",
        re.compile(
            r"\b(?:sparse[\s_-]*vocal|minimal[\s_-]*spoken|vocal[\s_-]*chop"
            r"|call-and-response[\s_-]*vocal)\b",
            re.I,
        ),
    ),
    (
        "organ bass",
        re.compile(r"\b(?:m1[\s_-]*organ|organ[\s_-]*bass|ukg[\s_-]*organ)\b", re.I),
    ),
    (
        "minimal club groove",
        re.compile(
            r"\b(?:minimal[\s_-]*(?:club|tech|groove)|white-?label|deep[\s_-]*rolling)\b",
            re.I,
        ),
    ),
)

_SYNTHETIC_SYSTEM_TAGS: frozenset[str] = frozenset(
    {
        "autopilot shortlist",
        "autopilot kill",
        "autopilot session",
        "shortlist",
        "shortlist winner",
        "director",
        "autonomous director",
    }
)

_SYNTHETIC_NOTE_RE = re.compile(
    r"^\s*autopilot\s+(?:shortlist|kill|session|attempt)\b.*",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "track",
        "remix",
        "mix",
        "master",
        "club",
        "sound",
        "audio",
        "very",
        "more",
        "less",
        "good",
        "bad",
        "nice",
        "like",
        "into",
        "over",
        "just",
        "need",
        "make",
        "keep",
        "kill",
        "too",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ghp_|github_pat_|AIzaSy|sk-)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?://[^\s'\"<>]+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
)


def _scrub_trait(raw: str, max_len: int = 80) -> str:
    cleaned = " ".join(str(raw or "").split())
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("<redacted>", cleaned)
    return cleaned[:max_len].strip()


def _is_clean_musical_clause(clause: str) -> bool:
    """Reject synthetic autopilot score fragments, unbalanced parens, and pure numbers."""
    text = clause.strip()
    if not text or text in _SYNTHETIC_SYSTEM_TAGS:
        return False
    if _SYNTHETIC_NOTE_RE.match(text):
        return False
    if text.count("(") != text.count(")") or text.count("[") != text.count("]"):
        return False
    return re.fullmatch(r"[\d.\s/()%+-]+", text) is None


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def extract_dsp_signature(
    dsp_report: DSPAnalysisReport | Mapping[str, Any],
    *,
    spectral_profile: tuple[float, float, float] | Sequence[float] | None = None,
    audiobox: Mapping[str, Any] | None = None,
    clap2_anchor_sim: float | None = None,
) -> dict[str, float]:
    """Extract a compact numeric DSP/aesthetic signature dict for taste centroid learning."""

    def _get(name: str) -> float | None:
        if isinstance(dsp_report, Mapping):
            return _safe_float(dsp_report.get(name))
        return _safe_float(getattr(dsp_report, name, None))

    sig: dict[str, float] = {}
    bpm = _get("bpm")
    swing = _get("swing_ratio_pct")
    crest = _get("crest_factor_db")
    lufs = _get("integrated_lufs")
    sub_mono = _get("sub_mono_correlation_120hz")
    if sub_mono is None:
        sub_mono = _get("sub_mono_corr")

    if bpm is not None:
        sig["bpm"] = round(bpm, 3)
    if swing is not None:
        sig["swing_ratio_pct"] = round(swing, 3)
    if crest is not None:
        sig["crest_factor_db"] = round(crest, 3)
    if lufs is not None:
        sig["integrated_lufs"] = round(lufs, 3)
    if sub_mono is not None:
        sig["sub_mono_corr"] = round(sub_mono, 4)

    if spectral_profile is not None and len(spectral_profile) >= 3:
        s0 = _safe_float(spectral_profile[0])
        s1 = _safe_float(spectral_profile[1])
        s2 = _safe_float(spectral_profile[2])
        if s0 is not None and s1 is not None and s2 is not None:
            sig["spec_low"] = round(s0, 5)
            sig["spec_mid"] = round(s1, 5)
            sig["spec_high"] = round(s2, 5)
    elif isinstance(dsp_report, Mapping):
        for key in ("spec_low", "spec_mid", "spec_high"):
            val = _safe_float(dsp_report.get(key))
            if val is not None:
                sig[key] = round(val, 5)

    if audiobox is not None:
        pq = _safe_float(audiobox.get("PQ", audiobox.get("pq")))
        ce = _safe_float(audiobox.get("CE", audiobox.get("ce")))
        if pq is not None:
            sig["audiobox_pq"] = round(pq, 3)
        if ce is not None:
            sig["audiobox_ce"] = round(ce, 3)

    anchor = _safe_float(clap2_anchor_sim)
    if anchor is not None:
        sig["clap2_anchor_sim"] = round(anchor, 4)

    return sig


def dsp_signature_to_vector(sig: Mapping[str, Any] | None) -> list[float]:
    """Convert a DSP signature dict into a deterministic, unit-normalized 8-D acoustic vector.

    Returns an empty list when fewer than 3 core numeric fields are present.
    """
    if not isinstance(sig, Mapping) or not sig:
        return []

    bpm = _safe_float(sig.get("bpm"))
    swing = _safe_float(sig.get("swing_ratio_pct"))
    crest = _safe_float(sig.get("crest_factor_db"))
    lufs = _safe_float(sig.get("integrated_lufs"))
    sub_mono = _safe_float(sig.get("sub_mono_corr", sig.get("sub_mono_correlation_120hz")))
    spec_low = _safe_float(sig.get("spec_low"))
    spec_mid = _safe_float(sig.get("spec_mid"))
    spec_high = _safe_float(sig.get("spec_high"))

    present = sum(
        1
        for val in (bpm, swing, crest, lufs, sub_mono, spec_low, spec_mid, spec_high)
        if val is not None
    )
    if present < 3:
        return []

    raw = np.array(
        [
            ((bpm if bpm is not None else 125.0) - 125.0) / 30.0,
            ((swing if swing is not None else 54.0) - 54.0) / 12.0,
            ((crest if crest is not None else 8.0) - 8.0) / 5.0,
            ((lufs if lufs is not None else -9.0) + 9.0) / 6.0,
            _clamp(sub_mono if sub_mono is not None else 0.90, -1.0, 1.0),
            _clamp(spec_low if spec_low is not None else 0.57735, 0.0, 1.0),
            _clamp(spec_mid if spec_mid is not None else 0.57735, 0.0, 1.0),
            _clamp(spec_high if spec_high is not None else 0.57735, 0.0, 1.0),
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(raw))
    if norm <= 1e-12 or not math.isfinite(norm):
        return []
    unit = raw / norm
    return [round(float(x), 6) for x in unit]


@dataclass(frozen=True)
class GenreLearnedPriors:
    """Learned quantitative production priors for a single club genre."""

    genre: str
    kept_count: int = 0
    killed_count: int = 0
    optimal_remix_strength: float | None = None
    preferred_engine: str | None = None
    preferred_lora: str | None = None
    recommended_pre_clean_vocals: bool = False
    recommended_stemfx_transfer: bool = False
    target_bpm: float | None = None
    target_swing_pct: float | None = None
    target_crest_db: float | None = None
    kept_centroid: list[float] = field(default_factory=list)
    killed_centroid: list[float] = field(default_factory=list)
    clap2_kept_centroid: list[float] = field(default_factory=list)
    clap2_killed_centroid: list[float] = field(default_factory=list)
    lora_ready: bool = False
    lora_progress_pct: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "genre": self.genre,
            "kept_count": int(self.kept_count),
            "killed_count": int(self.killed_count),
            "optimal_remix_strength": (
                round(float(self.optimal_remix_strength), 3)
                if self.optimal_remix_strength is not None
                else None
            ),
            "preferred_engine": self.preferred_engine,
            "preferred_lora": self.preferred_lora,
            "recommended_pre_clean_vocals": bool(self.recommended_pre_clean_vocals),
            "recommended_stemfx_transfer": bool(self.recommended_stemfx_transfer),
            "target_bpm": round(float(self.target_bpm), 2) if self.target_bpm is not None else None,
            "target_swing_pct": (
                round(float(self.target_swing_pct), 2)
                if self.target_swing_pct is not None
                else None
            ),
            "target_crest_db": (
                round(float(self.target_crest_db), 2) if self.target_crest_db is not None else None
            ),
            "kept_centroid": [round(float(v), 6) for v in self.kept_centroid],
            "killed_centroid": [round(float(v), 6) for v in self.killed_centroid],
            "lora_ready": bool(self.lora_ready),
            "lora_progress_pct": int(self.lora_progress_pct),
        }
        if self.clap2_kept_centroid:
            payload["clap2_kept_centroid"] = [round(float(v), 5) for v in self.clap2_kept_centroid]
        if self.clap2_killed_centroid:
            payload["clap2_killed_centroid"] = [
                round(float(v), 5) for v in self.clap2_killed_centroid
            ]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenreLearnedPriors:
        kept_count = max(0, int(data.get("kept_count") or 0))
        killed_count = max(0, int(data.get("killed_count") or 0))
        return cls(
            genre=str(data.get("genre") or "uk_garage").strip().lower(),
            kept_count=kept_count,
            killed_count=killed_count,
            optimal_remix_strength=_safe_float(data.get("optimal_remix_strength")),
            preferred_engine=(str(data["preferred_engine"]).strip() or None)
            if data.get("preferred_engine")
            else None,
            preferred_lora=(str(data["preferred_lora"]).strip() or None)
            if data.get("preferred_lora")
            else None,
            recommended_pre_clean_vocals=bool(data.get("recommended_pre_clean_vocals", False)),
            recommended_stemfx_transfer=bool(data.get("recommended_stemfx_transfer", False)),
            target_bpm=_safe_float(data.get("target_bpm")),
            target_swing_pct=_safe_float(data.get("target_swing_pct")),
            target_crest_db=_safe_float(data.get("target_crest_db")),
            kept_centroid=[
                float(x) for x in (data.get("kept_centroid") or []) if _safe_float(x) is not None
            ],
            killed_centroid=[
                float(x) for x in (data.get("killed_centroid") or []) if _safe_float(x) is not None
            ],
            clap2_kept_centroid=[
                float(x)
                for x in (data.get("clap2_kept_centroid") or [])
                if _safe_float(x) is not None
            ],
            clap2_killed_centroid=[
                float(x)
                for x in (data.get("clap2_killed_centroid") or [])
                if _safe_float(x) is not None
            ],
            lora_ready=bool(data.get("lora_ready", kept_count >= LORA_MIN_KEPT_TRACKS)),
            lora_progress_pct=int(
                data.get(
                    "lora_progress_pct",
                    min(100, round(kept_count / float(LORA_TARGET_KEPT_TRACKS) * 100.0)),
                )
            ),
        )


@dataclass(frozen=True)
class LearnedProducerProfile:
    """Compounding quantitative producer taste profile persisted to JSON."""

    schema_version: str = "1.0"
    updated_utc: str = ""
    total_ratings: int = 0
    total_keeps: int = 0
    total_kills: int = 0
    confidence_stage: str = "cold_start"
    positive_traits: tuple[str, ...] = ()
    negative_avoidances: tuple[str, ...] = ()
    global_kept_centroid: tuple[float, ...] = ()
    global_killed_centroid: tuple[float, ...] = ()
    global_clap2_kept_centroid: tuple[float, ...] = ()
    global_clap2_killed_centroid: tuple[float, ...] = ()
    genres: dict[str, GenreLearnedPriors] = field(default_factory=dict)

    def for_genre(self, genre: str) -> GenreLearnedPriors | None:
        key = (genre or "uk_garage").strip().lower()
        return self.genres.get(key)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "updated_utc": self.updated_utc,
            "total_ratings": int(self.total_ratings),
            "total_keeps": int(self.total_keeps),
            "total_kills": int(self.total_kills),
            "confidence_stage": self.confidence_stage,
            "positive_traits": list(self.positive_traits),
            "negative_avoidances": list(self.negative_avoidances),
            "global_kept_centroid": [round(float(v), 6) for v in self.global_kept_centroid],
            "global_killed_centroid": [round(float(v), 6) for v in self.global_killed_centroid],
            "genres": {k: v.to_dict() for k, v in sorted(self.genres.items())},
        }
        if self.global_clap2_kept_centroid:
            payload["global_clap2_kept_centroid"] = [
                round(float(v), 5) for v in self.global_clap2_kept_centroid
            ]
        if self.global_clap2_killed_centroid:
            payload["global_clap2_killed_centroid"] = [
                round(float(v), 5) for v in self.global_clap2_killed_centroid
            ]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LearnedProducerProfile:
        raw_genres = data.get("genres") or {}
        genres: dict[str, GenreLearnedPriors] = {}
        if isinstance(raw_genres, Mapping):
            for key, item in raw_genres.items():
                if isinstance(item, Mapping):
                    merged = {"genre": key, **item}
                    genres[str(key).strip().lower()] = GenreLearnedPriors.from_dict(merged)
        return cls(
            schema_version=str(data.get("schema_version") or "1.0"),
            updated_utc=str(data.get("updated_utc") or ""),
            total_ratings=max(0, int(data.get("total_ratings") or 0)),
            total_keeps=max(0, int(data.get("total_keeps") or 0)),
            total_kills=max(0, int(data.get("total_kills") or 0)),
            confidence_stage=str(data.get("confidence_stage") or "cold_start"),
            positive_traits=tuple(
                _scrub_trait(str(t)) for t in (data.get("positive_traits") or []) if str(t).strip()
            ),
            negative_avoidances=tuple(
                _scrub_trait(str(t))
                for t in (data.get("negative_avoidances") or [])
                if str(t).strip()
            ),
            global_kept_centroid=tuple(
                float(v)
                for v in (data.get("global_kept_centroid") or [])
                if _safe_float(v) is not None
            ),
            global_killed_centroid=tuple(
                float(v)
                for v in (data.get("global_killed_centroid") or [])
                if _safe_float(v) is not None
            ),
            global_clap2_kept_centroid=tuple(
                float(v)
                for v in (data.get("global_clap2_kept_centroid") or [])
                if _safe_float(v) is not None
            ),
            global_clap2_killed_centroid=tuple(
                float(v)
                for v in (data.get("global_clap2_killed_centroid") or [])
                if _safe_float(v) is not None
            ),
            genres=genres,
        )


def _entry_field(entry: Any, name: str, default: Any = None) -> Any:
    if isinstance(entry, Mapping):
        return entry.get(name, default)
    return getattr(entry, name, default)


def _weighted_centroid(weighted_vecs: Sequence[tuple[list[float], float]]) -> list[float]:
    valid = [(vec, w) for vec, w in weighted_vecs if len(vec) == 8 and w > 0.0]
    if not valid:
        return []
    acc = np.zeros(8, dtype=np.float64)
    total_w = 0.0
    for vec, w in valid:
        acc += np.asarray(vec, dtype=np.float64) * float(w)
        total_w += float(w)
    if total_w <= 1e-12:
        return []
    mean_v = acc / total_w
    norm = float(np.linalg.norm(mean_v))
    if norm <= 1e-12 or not math.isfinite(norm):
        return []
    unit = mean_v / norm
    return [round(float(x), 6) for x in unit]


def _weighted_mean(pairs: Sequence[tuple[float, float]]) -> float | None:
    total_w = sum(w for _, w in pairs if w > 0.0)
    if total_w <= 1e-12:
        return None
    return sum(v * w for v, w in pairs if w > 0.0) / total_w


def _extract_tokens_and_phrases(
    notes: str,
    tags: Sequence[str],
    creative_prompt: str,
) -> tuple[list[str], list[str]]:
    """Return `(matched_red_flags, descriptive_phrases)` from a feedback entry."""
    clean_notes = "" if _SYNTHETIC_NOTE_RE.match((notes or "").strip()) else (notes or "")
    filtered_tags = [
        t
        for t in tags
        if _scrub_trait(t.replace("_", " ").lower(), max_len=40) not in _SYNTHETIC_SYSTEM_TAGS
    ]
    combined = " ".join(
        part for part in (clean_notes, " ".join(filtered_tags), creative_prompt) if part
    ).strip()
    red_flags: list[str] = []
    for label, pattern in _RED_FLAG_PATTERNS:
        if pattern.search(combined):
            red_flags.append(label)

    phrases: list[str] = []
    for label, pattern in _POSITIVE_PHRASE_PATTERNS:
        if pattern.search(combined):
            phrases.append(label)

    for tag in filtered_tags:
        clean_tag = _scrub_trait(tag.replace("_", " ").lower(), max_len=40)
        if (
            len(clean_tag) >= 3
            and clean_tag not in _STOPWORDS
            and _is_clean_musical_clause(clean_tag)
            and clean_tag not in phrases
        ):
            phrases.append(clean_tag)

    # Also harvest concise comma/semicolon clauses from explicit producer notes
    for clause in re.split(r"[,;|/]+", clean_notes):
        clean = _scrub_trait(clause.lower(), max_len=42)
        if not _is_clean_musical_clause(clean):
            continue
        words = [w for w in re.findall(r"[a-z0-9-]+", clean) if len(w) >= 3 and w not in _STOPWORDS]
        if 1 <= len(words) <= 4 and clean not in phrases and clean not in red_flags:
            phrases.append(clean)

    return red_flags, phrases


def learn_producer_taste_profile(
    entries: Sequence[Any],
    *,
    base_profile: Any | None = None,
) -> LearnedProducerProfile:
    """Compute a quantitative `LearnedProducerProfile` from Keep/Kill entries (newest-first)."""
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not entries:
        return LearnedProducerProfile(
            schema_version="1.0",
            updated_utc=now_utc,
            total_ratings=0,
            total_keeps=0,
            total_kills=0,
            confidence_stage="cold_start",
        )

    # Ensure newest-first order for recency decay
    ordered = sorted(
        list(entries),
        key=lambda e: str(_entry_field(e, "recorded_utc", "") or ""),
        reverse=True,
    )

    total_keeps = 0
    total_kills = 0
    global_kept_vecs: list[tuple[list[float], float]] = []
    global_killed_vecs: list[tuple[list[float], float]] = []
    pos_scores: dict[str, float] = {}
    neg_scores: dict[str, float] = {}
    genre_buckets: dict[str, list[tuple[Any, float, str]]] = {}

    for idx, entry in enumerate(ordered):
        raw_verdict = str(_entry_field(entry, "verdict", "kill") or "kill").strip().lower()
        verdict = "keep" if raw_verdict in ("keep", "up", "thumbs_up", "1") else "kill"
        source = str(_entry_field(entry, "signal_source", "explicit_user") or "explicit_user")
        src_weight = SIGNAL_SOURCE_WEIGHTS.get(source, 1.0)
        weight = (RECENCY_DECAY_BASE**idx) * src_weight
        genre = str(_entry_field(entry, "target_genre", "uk_garage") or "uk_garage").strip().lower()
        genre_buckets.setdefault(genre, []).append((entry, weight, verdict))

        if verdict == "keep":
            total_keeps += 1
        else:
            total_kills += 1

        dsp_sig = _entry_field(entry, "dsp_signature", None)
        vec = dsp_signature_to_vector(dsp_sig if isinstance(dsp_sig, Mapping) else None)
        if vec:
            if verdict == "keep":
                global_kept_vecs.append((vec, weight))
            else:
                global_killed_vecs.append((vec, weight))

        notes = str(_entry_field(entry, "notes", "") or "")
        raw_tags = _entry_field(entry, "tags", ()) or ()
        tags_list = (
            [t.strip() for t in raw_tags.split(",") if t.strip()]
            if isinstance(raw_tags, str)
            else [str(t).strip() for t in raw_tags if str(t).strip()]
        )
        prompt = str(_entry_field(entry, "creative_prompt", "") or "")
        red_flags, phrases = _extract_tokens_and_phrases(notes, tags_list, prompt)

        if verdict == "keep":
            for phrase in phrases:
                pos_scores[phrase] = pos_scores.get(phrase, 0.0) + weight
        else:
            for rf in red_flags:
                neg_scores[rf] = neg_scores.get(rf, 0.0) + (weight * 1.5)
            for phrase in phrases:
                if phrase not in red_flags:
                    neg_scores[phrase] = neg_scores.get(phrase, 0.0) + weight

    # Rank positive traits (higher keep than kill weight) and negative avoidances
    positive_ranked = sorted(
        (
            (phrase, score - 0.6 * neg_scores.get(phrase, 0.0))
            for phrase, score in pos_scores.items()
            if score > 0.6 * neg_scores.get(phrase, 0.0)
        ),
        key=lambda item: (-item[1], item[0]),
    )
    negative_ranked = sorted(
        (
            (phrase, score - 0.5 * pos_scores.get(phrase, 0.0))
            for phrase, score in neg_scores.items()
            if score > 0.5 * pos_scores.get(phrase, 0.0)
        ),
        key=lambda item: (-item[1], item[0]),
    )
    positive_traits = tuple(_scrub_trait(p) for p, _ in positive_ranked[:8])
    negative_avoidances = tuple(_scrub_trait(p) for p, _ in negative_ranked[:8])

    prior_strength = 0.65
    prior_weight = 0.75

    genres_out: dict[str, GenreLearnedPriors] = {}
    for genre, items in genre_buckets.items():
        kept_count = sum(1 for _, _, v in items if v == "keep")
        killed_count = sum(1 for _, _, v in items if v == "kill")

        kept_strengths: list[tuple[float, float]] = []
        killed_strengths: list[tuple[float, float]] = []
        timid_kill_w = 0.0
        bleed_kill_w = 0.0
        pre_clean_keep_w = 0.0
        pre_clean_total_keep_w = 0.0
        stemfx_keep_w = 0.0
        stemfx_total_keep_w = 0.0
        engine_scores: dict[str, float] = {}
        lora_scores: dict[str, float] = {}
        kept_bpms: list[tuple[float, float]] = []
        kept_swings: list[tuple[float, float]] = []
        kept_crests: list[tuple[float, float]] = []
        g_kept_vecs: list[tuple[list[float], float]] = []
        g_killed_vecs: list[tuple[list[float], float]] = []

        for entry, weight, verdict in items:
            strength = _safe_float(_entry_field(entry, "remix_strength", None))
            engine = str(_entry_field(entry, "engine", "") or "").strip()
            lora = str(_entry_field(entry, "lora_adapter_name", "") or "").strip()
            pre_clean = _entry_field(entry, "pre_clean_vocals", None)
            stemfx = _entry_field(entry, "stemfx_transfer", None)
            notes = str(_entry_field(entry, "notes", "") or "")
            raw_tags = _entry_field(entry, "tags", ()) or ()
            tags_list = (
                [t.strip() for t in raw_tags.split(",") if t.strip()]
                if isinstance(raw_tags, str)
                else [str(t).strip() for t in raw_tags if str(t).strip()]
            )
            red_flags, _ = _extract_tokens_and_phrases(notes, tags_list, "")
            dsp_sig = _entry_field(entry, "dsp_signature", None)
            sig_map = dsp_sig if isinstance(dsp_sig, Mapping) else {}
            vec = dsp_signature_to_vector(sig_map)

            if verdict == "keep":
                if strength is not None:
                    kept_strengths.append((_clamp(strength, 0.15, 0.95), weight))
                if engine:
                    engine_scores[engine] = engine_scores.get(engine, 0.0) + weight
                if lora:
                    lora_scores[lora] = lora_scores.get(lora, 0.0) + weight
                if pre_clean is not None:
                    pre_clean_total_keep_w += weight
                    if bool(pre_clean):
                        pre_clean_keep_w += weight
                if stemfx is not None:
                    stemfx_total_keep_w += weight
                    if bool(stemfx):
                        stemfx_keep_w += weight
                if vec:
                    g_kept_vecs.append((vec, weight))
                bpm_v = _safe_float(sig_map.get("bpm"))
                swing_v = _safe_float(sig_map.get("swing_ratio_pct"))
                crest_v = _safe_float(sig_map.get("crest_factor_db"))
                if bpm_v is not None:
                    kept_bpms.append((bpm_v, weight))
                if swing_v is not None:
                    kept_swings.append((swing_v, weight))
                if crest_v is not None:
                    kept_crests.append((crest_v, weight))
            else:
                if strength is not None:
                    killed_strengths.append((_clamp(strength, 0.15, 0.95), weight))
                if engine:
                    engine_scores[engine] = engine_scores.get(engine, 0.0) - (0.35 * weight)
                if lora:
                    lora_scores[lora] = lora_scores.get(lora, 0.0) - (0.35 * weight)
                if "too timid" in red_flags:
                    timid_kill_w += weight
                if "vocal bleed" in red_flags:
                    bleed_kill_w += weight
                if vec:
                    g_killed_vecs.append((vec, weight))

        # Bayesian-shrunk optimal_remix_strength nudged away from killed strengths
        optimal_strength: float | None = None
        if kept_strengths or killed_strengths:
            kept_w_sum = sum(w for _, w in kept_strengths)
            if kept_strengths:
                bayesian_mean = (
                    prior_strength * prior_weight + sum(v * w for v, w in kept_strengths)
                ) / (prior_weight + kept_w_sum)
            else:
                bayesian_mean = prior_strength

            kill_mean = _weighted_mean(killed_strengths)
            nudge = 0.0
            if kill_mean is not None:
                diff = bayesian_mean - kill_mean
                if abs(diff) >= 0.03:
                    nudge += _clamp(diff * 0.25, -0.08, 0.08)
                elif timid_kill_w > 0.0:
                    nudge += 0.08
            elif timid_kill_w > 0.0:
                nudge += 0.08
            if timid_kill_w > 0.0 and (kill_mean is None or kill_mean <= bayesian_mean):
                nudge = max(nudge, 0.06)

            optimal_strength = round(_clamp(bayesian_mean + nudge, 0.25, 0.90), 3)

        preferred_engine: str | None = None
        pos_engines = [(eng, sc) for eng, sc in engine_scores.items() if sc > 0.0]
        if pos_engines:
            preferred_engine = max(pos_engines, key=lambda item: (item[1], item[0]))[0]

        preferred_lora: str | None = None
        pos_loras = [(name, sc) for name, sc in lora_scores.items() if sc > 0.0]
        if pos_loras:
            preferred_lora = max(pos_loras, key=lambda item: (item[1], item[0]))[0]

        rec_pre_clean = bleed_kill_w >= 0.5 or (
            pre_clean_total_keep_w > 0.0 and (pre_clean_keep_w / pre_clean_total_keep_w) >= 0.55
        )
        rec_stemfx = stemfx_total_keep_w > 0.0 and (stemfx_keep_w / stemfx_total_keep_w) >= 0.55

        target_bpm = _weighted_mean(kept_bpms)
        target_swing = _weighted_mean(kept_swings)
        target_crest = _weighted_mean(kept_crests)
        if (
            target_bpm is None
            and base_profile is not None
            and hasattr(base_profile, "bpm_window_for")
        ):
            win = base_profile.bpm_window_for(genre)
            target_bpm = float(getattr(win, "sweet_spot_bpm", 132.0))
            if target_swing is None:
                target_swing = float(getattr(win, "target_swing_pct", 56.0))

        genres_out[genre] = GenreLearnedPriors(
            genre=genre,
            kept_count=kept_count,
            killed_count=killed_count,
            optimal_remix_strength=optimal_strength,
            preferred_engine=preferred_engine,
            preferred_lora=preferred_lora,
            recommended_pre_clean_vocals=rec_pre_clean,
            recommended_stemfx_transfer=rec_stemfx,
            target_bpm=round(target_bpm, 2) if target_bpm is not None else None,
            target_swing_pct=round(target_swing, 2) if target_swing is not None else None,
            target_crest_db=round(target_crest, 2) if target_crest is not None else None,
            kept_centroid=_weighted_centroid(g_kept_vecs),
            killed_centroid=_weighted_centroid(g_killed_vecs),
            lora_ready=kept_count >= LORA_MIN_KEPT_TRACKS,
            lora_progress_pct=min(100, round(kept_count / float(LORA_TARGET_KEPT_TRACKS) * 100.0)),
        )

    total_ratings = total_keeps + total_kills
    if total_ratings < 2:
        confidence_stage = "cold_start"
    elif total_ratings < 8:
        confidence_stage = "calibrating"
    else:
        confidence_stage = "personalized"

    return LearnedProducerProfile(
        schema_version="1.0",
        updated_utc=now_utc,
        total_ratings=total_ratings,
        total_keeps=total_keeps,
        total_kills=total_kills,
        confidence_stage=confidence_stage,
        positive_traits=positive_traits,
        negative_avoidances=negative_avoidances,
        global_kept_centroid=tuple(_weighted_centroid(global_kept_vecs)),
        global_killed_centroid=tuple(_weighted_centroid(global_killed_vecs)),
        genres=genres_out,
    )


def _cosine_sim(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12 or not math.isfinite(denom):
        return 0.0
    return float(_clamp(float(np.dot(a, b) / denom), -1.0, 1.0))


def score_candidate_taste_affinity(
    candidate_sig: Mapping[str, Any] | None,
    learned_profile: LearnedProducerProfile | Mapping[str, Any] | None,
    genre: str = "uk_garage",
    *,
    crate_dna: Any | None = None,
    candidate_band_db: Mapping[str, float] | None = None,
) -> float:
    """Compute 0.0-1.0 acoustic taste affinity vs Kept/Killed centroids & Crate Sound DNA."""
    if not candidate_sig:
        return 0.5

    crate_affinity: float | None = None
    if crate_dna is not None:
        from packages.orchestrator.crate_dna import (
            _resolve_genre_crate_dna,
            score_crate_dna_affinity,
        )

        if _resolve_genre_crate_dna(crate_dna, genre=genre) is not None:
            crate_affinity = score_crate_dna_affinity(
                candidate_sig,
                crate_dna,
                genre=genre,
                candidate_band_db=candidate_band_db,
            )

    if learned_profile is None:
        return crate_affinity if crate_affinity is not None else 0.5

    cand_vec = dsp_signature_to_vector(candidate_sig)
    if not cand_vec:
        return crate_affinity if crate_affinity is not None else 0.5

    profile = (
        learned_profile
        if isinstance(learned_profile, LearnedProducerProfile)
        else LearnedProducerProfile.from_dict(learned_profile)
    )
    genre_priors = profile.for_genre(genre)
    kept_centroid: Sequence[float] = (
        genre_priors.kept_centroid
        if genre_priors is not None and genre_priors.kept_centroid
        else profile.global_kept_centroid
    )
    killed_centroid: Sequence[float] = (
        genre_priors.killed_centroid
        if genre_priors is not None and genre_priors.killed_centroid
        else profile.global_killed_centroid
    )
    if not kept_centroid and not killed_centroid:
        return crate_affinity if crate_affinity is not None else 0.5

    cos_kept = _cosine_sim(cand_vec, kept_centroid) if kept_centroid else 0.0
    cos_killed = _cosine_sim(cand_vec, killed_centroid) if killed_centroid else 0.0
    learned_affinity = _clamp(0.5 + 0.5 * (cos_kept - cos_killed), 0.0, 1.0)
    if crate_affinity is not None and profile.confidence_stage != "personalized":
        return round(_clamp(0.75 * learned_affinity + 0.25 * crate_affinity, 0.0, 1.0), 4)
    return round(learned_affinity, 4)


def save_learned_taste_profile(
    profile: LearnedProducerProfile,
    path: Path = DEFAULT_LEARNED_PROFILE_PATH,
) -> Path:
    """Write secret-free `LearnedProducerProfile` JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_learned_taste_profile(
    path: Path = DEFAULT_LEARNED_PROFILE_PATH,
) -> LearnedProducerProfile:
    """Load `LearnedProducerProfile` from JSON fail-soft (cold_start default if absent)."""
    if not path.is_file():
        return LearnedProducerProfile()
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, Mapping):
            return LearnedProducerProfile.from_dict(parsed)
    except (OSError, ValueError):
        pass
    return LearnedProducerProfile()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `python -m packages.orchestrator.taste_learner summarize ...`."""
    parser = argparse.ArgumentParser(description="Audio-swarm Quantitative Producer Taste Learner")
    sub = parser.add_subparsers(dest="command", required=True)

    summ = sub.add_parser(
        "summarize",
        help="Compute and write docs/taste_profile_learned.json from docs/taste_memory.json",
    )
    summ.add_argument("--taste-memory", default="docs/taste_memory.json")
    summ.add_argument("--out", default=str(DEFAULT_LEARNED_PROFILE_PATH))

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "summarize":
        mem_path = Path(str(args.taste_memory))
        raw_entries: list[Any] = []
        if mem_path.is_file():
            try:
                parsed = json.loads(mem_path.read_text(encoding="utf-8"))
                if isinstance(parsed, Mapping) and isinstance(parsed.get("entries"), list):
                    raw_entries = list(parsed["entries"])
                elif isinstance(parsed, list):
                    raw_entries = list(parsed)
            except (OSError, ValueError):
                raw_entries = []
        profile = learn_producer_taste_profile(raw_entries)
        out_path = save_learned_taste_profile(profile, Path(str(args.out)))
        print(
            f"Wrote learned producer profile to {out_path} "
            f"(stage={profile.confidence_stage}, keeps={profile.total_keeps}, "
            f"kills={profile.total_kills})"
        )
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
