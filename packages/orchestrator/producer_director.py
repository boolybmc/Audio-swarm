"""Autonomous Executive Producer Director ("Booly Producer Director").

Combines complete internal knowledge of the Audio-swarm architecture (cached Modal
models, engines, Meta Stem Fission, Hybrid Club Humanizer, 16-Bar DJ Extended Mix,
Harsh 5-Axis + TuneJury B1L Critic, and $0/month budget caps) with:
- Curated human UKG / Speed Garage / Bassline / Tech House Artist DNA & music theory
  (`config/producer_artist_dna.yaml`)
- Compounding Keep/Kill producer taste memory (`docs/taste_memory.json` +
  `docs/taste_profile_learned.json`)
- Swarm run telemetry & cached weights (`docs/model_cache_status.json`, `docs/run_history.json`)
- Persistent novelty/diversity memory (`docs/director_state.json`) so consecutive tracks
  never repeat the same artist blend or Camelot key

CRITICAL ORIGINALITY & ANTI-AI GUARANTEE:
- Translates artist inspirations into concrete sonic engineering physics (drum kits,
  micro-timing swing %, bass topology, chord voicings, arrangement phrasing, mix
  texture) + an Originality Twist — NEVER pasting artist names into neural synth
  prompts so outputs stay 100% original, legally clean, and human-sounding.
- Defaults to studio-fidelity low-shimmer engines (`ace_music_v1_flash` for originals,
  `ace_step_15_xl_sft` 50-step CFG or `humaneness_jukebox_12` MixGRPO for remixes) +
  `club_humanizer=True` + `club_humanize_stems=True` + `dj_extended_mix=True` so masters
  sound club-played rather than AI-generated.

CLI:
    python -m packages.orchestrator.producer_director catalog
    python -m packages.orchestrator.producer_director plan --genre uk_garage --artists sammy_virji
    python -m packages.orchestrator.producer_director run --mode originals_only
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]

from packages.contracts import TargetGenre
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient
from packages.orchestrator.autopilot_producer import (
    DEFAULT_AUTOPILOT_DIGEST_PATH,
    AttemptExecutor,
    AutopilotSessionConfig,
    AutopilotSessionResult,
    CriticEvaluator,
    run_autopilot_session,
)
from packages.orchestrator.hit_dna import (
    MelodicDensity,
    VocalMode,
    get_melodic_density_spec,
    get_vocal_mode_spec,
    resolve_melodic_density,
    resolve_vocal_mode,
    strip_melodic_chords_from_caption,
)
from packages.orchestrator.prompt_compiler import (
    camelot_to_musical_key,
    compile_taste_scaps_prompt,
)
from packages.orchestrator.runner import (
    DEFAULT_LATEST_STATUS_PATH,
    DEFAULT_RUN_HISTORY_PATH,
    SynthEngineChoice,
    compute_free_tier_telemetry,
)
from packages.orchestrator.taste_learner import (
    DEFAULT_LEARNED_PROFILE_PATH,
    LearnedProducerProfile,
    load_learned_taste_profile,
)
from packages.orchestrator.taste_memory import (
    DEFAULT_TASTE_MEMORY_JSON_PATH,
    ProducerTasteProfile,
    TasteMemoryStore,
    _resolve_config_path,
    load_producer_taste_profile,
)
from packages.workers import load_modal_policy

DirectorMode = Literal["originals_only", "remixes_only", "mixed_auto"]
VocalStyle = Literal[
    "build_hook_only",
    "micro_chops",
    "deadpan_mantra",
    "instrumental_dub",
    "short_vocal_hook",
    "chopped_ukg",
    "soulful_hook",
    "minimal_spoken",
]

DEFAULT_ARTIST_DNA_PATH = _resolve_config_path("producer_artist_dna.yaml")
DEFAULT_MODEL_CACHE_STATUS_PATH = Path("docs/model_cache_status.json")
DEFAULT_DIRECTOR_STATE_PATH = Path("docs/director_state.json")
MAX_DIRECTOR_HISTORY = 30
VALID_GENRES: tuple[TargetGenre, ...] = ("uk_garage", "speed_garage", "bassline", "tech_house")

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ghp_|github_pat_|AIzaSy|sk-)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?://[^\s'\"<>]+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(
        r"(?:api_key|token|secret|password|refresh_token)=[^&\s'\"]+",
        re.IGNORECASE,
    ),
)

_VOCAL_STYLE_DIRECTIVES: dict[str, str] = {
    "build_hook_only": (
        "Single iconic 2-to-5 word dry conversational vocal hook landing strictly on the "
        "pre-drop build before a 1-bar cutout, leaving Drop 1 and Drop 2 90% pure drums and bass"
    ),
    "micro_chops": (
        "Chopped rhythmic UK vocal syllables and pitched R&B micro-slices treated like "
        "percussion hits — zero verses or full sentences"
    ),
    "chopped_ukg": (
        "Chopped rhythmic UK vocal syllables and pitched R&B micro-slices sidechained tightly "
        "to the kick, leaving spacious instrumental grooves between hooks"
    ),
    "short_vocal_hook": (
        "Sparse soulful vintage-sampled vocal refrain on builds and breakdown with spacious "
        "instrumental club drops and zero pop verses"
    ),
    "soulful_hook": (
        "Warm soulful vocal hook with crisp studio presence, tasteful dub-delay throws on "
        "phrase endings, and dry intimate vocal pocket"
    ),
    "deadpan_mantra": (
        "Charismatic bone-dry spoken deadpan 1-line club vocal mantra tucked on builds and "
        "bar turnarounds with zero pop singing"
    ),
    "minimal_spoken": (
        "Charismatic bone-dry spoken/deadpan club vocal refrain tucked cleanly above the "
        "percussion pocket with zero cheesy pop melody"
    ),
    "instrumental_dub": (
        "Strictly instrumental club dubplate — zero lead vocals, letting drums, sub-bass, "
        "and percussive ear-candy carry full dancefloor tension"
    ),
}

_ENGINE_CACHE_KEYS: dict[SynthEngineChoice, str] = {
    "ace_step_15_xl_sft": "ace_step_xl_sft",
    "humaneness_jukebox_12": "humaneness_jukebox_12",
    "ace_step_15_xl": "ace_step_xl_turbo",
    "ace_music_v1_flash": "ace_music_v1_flash",
    "magenta_rt3_layer": "mrt3",
}


def _scrub(raw: str, max_len: int = 1800) -> str:
    cleaned = " ".join(str(raw or "").split()).strip()
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("<redacted>", cleaned)
    return cleaned[:max_len]


def _scrub_clean_boundary(raw: str, max_len: int = 520) -> str:
    """Scrub text and trim cleanly on a sentence/clause/word boundary (never mid-word)."""
    cleaned = _scrub(raw, max_len=max_len + 120)
    if len(cleaned) <= max_len:
        return cleaned
    window = cleaned[:max_len]
    min_clause_cut = int(max_len * 0.65)
    for sep in (". ", "; ", ", "):
        cut = window.rfind(sep)
        if cut >= min_clause_cut:
            suffix = "." if sep == ". " else ""
            return window[:cut].rstrip(" ,;.") + suffix
    word_cut = window.rfind(" ")
    if word_cut > 0:
        return window[:word_cut].rstrip(" ,;.")
    return window.rstrip(" ,;.")


def _normalize_ref_base_stem(filename: str) -> str:
    """Normalize a reference filename to a dedupe key stripping rip/copy/master/ext suffixes."""
    stem = Path(str(filename or "")).stem.lower()
    stem = re.sub(r"\[[^\]]*\]", " ", stem)
    stem = re.sub(r"\b(?:master|rip|copy|clean|dirty|extended|edit|flip|remix|demo)\b", " ", stem)
    stem = re.sub(r"\b\d{1,2}[ab]\b|\b1\d{2}\b", " ", stem)
    stem = re.sub(r"[^a-z0-9]+", " ", stem).strip()
    return stem or Path(str(filename or "")).stem.lower()


def _is_low_quality_ref_filename(filename: str) -> bool:
    """Identify low-quality rips, copies, or synthetic test placeholders."""
    low = str(filename or "").strip().lower()
    if not low:
        return True
    if low.startswith("test_track"):
        return True
    return bool(
        "[rip]" in low
        or re.search(r"(?:^|[\s_.-])rip(?:$|[\s_.-])", low)
        or re.search(r"(?:^|[\s_.-])copy(?:$|[\s_.-])", low)
    )


def _reference_quality_rank(filename: str) -> tuple[int, int, int, str]:
    """Lower tuple sorts first: clean > rip/copy, lossless > lossy, MASTER tag prioritized."""
    low = str(filename or "").strip().lower()
    ext = Path(low).suffix
    is_rip = 1 if _is_low_quality_ref_filename(low) else 0
    is_lossy = 0 if ext in (".flac", ".wav", ".aiff", ".aif") else 1
    is_master = 0 if "master" in low else 1
    return (is_rip, is_master, is_lossy, low)


def _dedupe_and_rank_references(candidates: Sequence[str], *, limit: int = 2) -> list[str]:
    """Filter low-quality rips when clean refs exist, rank best quality, and dedupe base stems."""
    cleaned = [str(f).strip() for f in candidates if str(f).strip()]
    if not cleaned:
        return []
    non_rip = [f for f in cleaned if not _is_low_quality_ref_filename(f)]
    pool = non_rip if non_rip else cleaned
    ranked = sorted(pool, key=_reference_quality_rank)

    picked: list[str] = []
    seen_stems: set[str] = set()
    for name in ranked:
        base_key = _normalize_ref_base_stem(name)
        if base_key in seen_stems:
            continue
        seen_stems.add(base_key)
        picked.append(name)
        if len(picked) >= limit:
            break
    return picked


def _select_genre_matching_references(
    drive_reference_files: Sequence[str],
    genre: TargetGenre,
) -> list[str]:
    """Select up to 2 clean, deduplicated Drive reference masters matching the target genre."""
    files = [str(f).strip() for f in drive_reference_files if str(f).strip()]
    if not files:
        return []
    if genre == "tech_house":
        include_tokens = (
            "tech",
            "house",
            "gorgon",
            "stussy",
            "pawsa",
            "fisher",
            "minimal",
            "deep",
            "versatile",
            "ibiza",
        )
        exclude_tokens = (
            "virji",
            "garage",
            "ukg",
            "2step",
            "2-step",
            "speed",
            "bassline",
            "ipc",
        )
        matched = [
            f
            for f in files
            if any(tok in f.lower() for tok in include_tokens)
            and not any(bad in f.lower() for bad in exclude_tokens)
        ]
        return _dedupe_and_rank_references(matched, limit=2)

    if genre in ("speed_garage", "bassline"):
        high_energy_tokens = (
            *genre.split("_"),
            "whippet",
            "damager",
            "140",
            "speed",
            "bassline",
            "notion",
            "oppidan",
            "silva",
            "main phase",
            "conducta",
            "virji",
            "ipc",
            "hackney",
            "garage",
            "ukg",
        )
        matched_fast = [f for f in files if any(tok in f.lower() for tok in high_energy_tokens)]
        return _dedupe_and_rank_references(matched_fast or files, limit=2)

    genre_tokens = (
        *genre.split("_"),
        "ukg",
        "garage",
        "virji",
        "ipc",
        "2step",
        "2-step",
        "hackney",
        "whippet",
        "need it",
        "overmono",
        "oppidan",
        "conducta",
        "notion",
        "burial",
    )
    matched = [f for f in files if any(tok in f.lower() for tok in genre_tokens)]
    return _dedupe_and_rank_references(matched or files, limit=2)


def _normalize_genre(raw: str) -> TargetGenre:
    val = (raw or "uk_garage").strip().lower().replace("-", "_").replace(" ", "_")
    if val in ("ukg", "garage", "2step", "2_step", "uk_garage"):
        return "uk_garage"
    if val in ("speed_garage", "speedgarage", "4x4_garage"):
        return "speed_garage"
    if val in ("bassline", "uk_bass", "bass_house", "sheffield_bassline"):
        return "bassline"
    if val in ("tech_house", "techhouse", "house", "minimal_tech", "deep_tech"):
        return "tech_house"
    return "uk_garage"


_PROTECTED_PROMPT_WORDS: frozenset[str] = frozenset(
    {"zero", "main", "phase", "club", "bass", "house", "dark", "deep", "soul", "live", "raw"}
)


def _strip_artist_names(text: str, artist_names: Sequence[str]) -> str:
    """Guarantee zero copyrighted artist names leak into neural synth prompts."""
    out = text
    for name in sorted(
        {n.strip() for n in artist_names if len(n.strip()) >= 3}, key=len, reverse=True
    ):
        # Strip full name and parenthetical variants case-insensitively.
        # Use (?<!\w)/(?!\w) instead of \b so names ending in ')' (e.g. "Zero (UK)") match cleanly.
        escaped = re.escape(name)
        out = re.sub(rf"(?<!\w){escaped}(?!\w)", "", out, flags=re.IGNORECASE)
        base = re.sub(r"\s*\([^)]*\)", "", name).strip()
        if (
            len(base) >= 4
            and base.lower() != name.lower()
            and base.lower() not in _PROTECTED_PROMPT_WORDS
        ):
            out = re.sub(rf"(?<!\w){re.escape(base)}(?!\w)", "", out, flags=re.IGNORECASE)
    # Collapse stray punctuation left by redactions
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    return out.strip()


@dataclass(frozen=True)
class ArtistDNAProfile:
    """Pure sonic engineering DNA for a single club producer archetype."""

    id: str
    name: str
    genre: TargetGenre
    substyle: str
    bpm_min: float
    bpm_max: float
    sweet_bpm: float
    swing_pct: float
    preferred_keys: tuple[str, ...]
    reference_vibes: tuple[str, ...]
    drum_dna: str
    bass_dna: str
    chord_synth_dna: str
    vocal_dna: str
    mix_texture: str
    arrangement_arc: str
    default_melodic_density: str = ""
    default_vocal_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "genre": self.genre,
            "substyle": self.substyle,
            "bpm_range": [self.bpm_min, self.bpm_max],
            "sweet_bpm": self.sweet_bpm,
            "swing_pct": self.swing_pct,
            "preferred_keys": list(self.preferred_keys),
            "reference_vibes": list(self.reference_vibes),
            "drum_dna": self.drum_dna,
            "bass_dna": self.bass_dna,
            "chord_synth_dna": self.chord_synth_dna,
            "vocal_dna": self.vocal_dna,
            "mix_texture": self.mix_texture,
            "arrangement_arc": self.arrangement_arc,
            "default_melodic_density": self.default_melodic_density,
            "default_vocal_mode": self.default_vocal_mode,
        }


@dataclass(frozen=True)
class OriginalityTwist:
    """Structural or sonic twist applied so every track stays unmistakably unique."""

    id: str
    label: str
    directive: str


@dataclass(frozen=True)
class ArtistDNACatalog:
    """Complete loaded catalog of Artist DNA profiles, anti-AI rules, and twists."""

    catalog_version: str
    global_negative_prompt: str
    human_groove_directives: tuple[str, ...]
    anti_clone_originality_rule: str
    originality_twists: tuple[OriginalityTwist, ...]
    artists: tuple[ArtistDNAProfile, ...]

    def by_id(self, artist_id: str) -> ArtistDNAProfile | None:
        key = (artist_id or "").strip().lower().replace("-", "_").replace(" ", "_")
        for artist in self.artists:
            if artist.id == key or artist.name.lower() == (artist_id or "").strip().lower():
                return artist
        # Partial match fallback (e.g. "virji" -> sammy_virji, "stussy" -> chris_stussy)
        for artist in self.artists:
            if key and (key in artist.id or key in artist.name.lower().replace(" ", "_")):
                return artist
        return None

    def for_genre(self, genre: str) -> list[ArtistDNAProfile]:
        norm = _normalize_genre(genre)
        return [a for a in self.artists if a.genre == norm]

    def all_artist_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.artists)


def load_artist_dna_catalog(path: Path | None = None) -> ArtistDNACatalog:
    """Load `config/producer_artist_dna.yaml` cleanly."""
    resolved = path if path is not None else DEFAULT_ARTIST_DNA_PATH
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}

    anti_ai = raw.get("anti_ai_humanization_rules") or {}
    twists: list[OriginalityTwist] = []
    for item in raw.get("originality_twists") or []:
        if isinstance(item, Mapping) and item.get("id"):
            twists.append(
                OriginalityTwist(
                    id=str(item["id"]).strip(),
                    label=str(item.get("label") or item["id"]).strip(),
                    directive=str(item.get("directive") or "").strip(),
                )
            )

    artists: list[ArtistDNAProfile] = []
    for item in raw.get("artists") or []:
        if not isinstance(item, Mapping) or not item.get("id"):
            continue
        bpm_pair = item.get("bpm_range") or [128.0, 134.0]
        bpm_min = float(bpm_pair[0]) if len(bpm_pair) >= 1 else 128.0
        bpm_max = float(bpm_pair[1]) if len(bpm_pair) >= 2 else bpm_min + 4.0
        artists.append(
            ArtistDNAProfile(
                id=str(item["id"]).strip().lower(),
                name=str(item.get("name") or item["id"]).strip(),
                genre=_normalize_genre(str(item.get("genre") or "uk_garage")),
                substyle=str(item.get("substyle") or "").strip(),
                bpm_min=bpm_min,
                bpm_max=bpm_max,
                sweet_bpm=float(item.get("sweet_bpm", (bpm_min + bpm_max) / 2.0)),
                swing_pct=float(item.get("swing_pct", 56.0)),
                preferred_keys=tuple(
                    str(k).strip().upper() for k in (item.get("preferred_keys") or ["8A"])
                ),
                reference_vibes=tuple(str(v).strip() for v in (item.get("reference_vibes") or [])),
                drum_dna=str(item.get("drum_dna") or "").strip(),
                bass_dna=str(item.get("bass_dna") or "").strip(),
                chord_synth_dna=str(item.get("chord_synth_dna") or "").strip(),
                vocal_dna=str(item.get("vocal_dna") or "").strip(),
                mix_texture=str(item.get("mix_texture") or "").strip(),
                arrangement_arc=str(item.get("arrangement_arc") or "").strip(),
                default_melodic_density=str(item.get("default_melodic_density") or "").strip(),
                default_vocal_mode=str(item.get("default_vocal_mode") or "").strip(),
            )
        )

    return ArtistDNACatalog(
        catalog_version=str(raw.get("catalog_version", "2026.12")),
        global_negative_prompt=str(anti_ai.get("global_negative_prompt") or "").strip(),
        human_groove_directives=tuple(
            str(d).strip() for d in (anti_ai.get("human_groove_directives") or []) if str(d).strip()
        ),
        anti_clone_originality_rule=str(anti_ai.get("anti_clone_originality_rule") or "").strip(),
        originality_twists=tuple(twists),
        artists=tuple(artists),
    )


@dataclass(frozen=True)
class SystemIntelligenceSnapshot:
    """Real-time snapshot of Audio-swarm cached models, spend, taste brain, and novelty history."""

    cached_models: dict[str, bool]
    available_loras: tuple[str, ...]
    modal_mtd_spend_usd: float
    modal_soft_cap_usd: float
    taste_stage: str
    total_ratings: int
    positive_traits: tuple[str, ...]
    negative_avoidances: tuple[str, ...]
    recent_artist_combos: tuple[str, ...]
    recent_keys: tuple[str, ...]
    recent_twists: tuple[str, ...]
    drive_input_files: tuple[str, ...] = ()
    drive_reference_files: tuple[str, ...] = ()
    recent_densities: tuple[str, ...] = ()

    @property
    def modal_remaining_usd(self) -> float:
        return round(max(0.0, self.modal_soft_cap_usd - self.modal_mtd_spend_usd), 4)


def load_system_intelligence(
    *,
    model_cache_path: Path = DEFAULT_MODEL_CACHE_STATUS_PATH,
    taste_memory_path: Path = DEFAULT_TASTE_MEMORY_JSON_PATH,
    learned_profile_path: Path = DEFAULT_LEARNED_PROFILE_PATH,
    run_history_path: Path = DEFAULT_RUN_HISTORY_PATH,
    director_state_path: Path = DEFAULT_DIRECTOR_STATE_PATH,
    drive_input_files: Sequence[str] = (),
    drive_reference_files: Sequence[str] = (),
) -> tuple[SystemIntelligenceSnapshot, LearnedProducerProfile]:
    """Gather awareness of cached Modal weights, budget, taste brain, and recent history."""
    cached_models: dict[str, bool] = {}
    available_loras: list[str] = []
    if model_cache_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            raw_cache = json.loads(model_cache_path.read_text(encoding="utf-8"))
            models_map = raw_cache.get("models") if isinstance(raw_cache, dict) else {}
            if isinstance(models_map, Mapping):
                for key, entry in models_map.items():
                    if isinstance(entry, Mapping):
                        cached_models[str(key)] = bool(entry.get("cached", False))
            for lora in raw_cache.get("loras") or []:
                if isinstance(lora, str) and lora.strip():
                    available_loras.append(lora.strip())
                elif isinstance(lora, Mapping) and lora.get("name"):
                    available_loras.append(str(lora["name"]).strip())

    policy = load_modal_policy()
    modal_soft_cap = float(policy.soft_cap_usd)
    modal_mtd_spend = 0.0
    if run_history_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            raw_hist = json.loads(run_history_path.read_text(encoding="utf-8"))
            runs = (
                raw_hist.get("runs", [])
                if isinstance(raw_hist, dict)
                else (raw_hist if isinstance(raw_hist, list) else [])
            )
            mtd = compute_free_tier_telemetry(runs, modal_soft_cap_usd=modal_soft_cap)
            modal_mtd_spend = max(0.0, float(mtd.get("modal_est_spend_usd", 0.0)))

    # Load learned taste profile (or refresh from taste_memory.json if present)
    learned = load_learned_taste_profile(learned_profile_path)
    if learned.total_ratings == 0 and taste_memory_path.is_file():
        store = TasteMemoryStore(json_path=taste_memory_path)
        learned = store.get_learned_profile()

    recent_combos: list[str] = []
    recent_keys: list[str] = []
    recent_twists: list[str] = []
    recent_densities: list[str] = []
    if director_state_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            raw_state = json.loads(director_state_path.read_text(encoding="utf-8"))
            history = raw_state.get("history") if isinstance(raw_state, dict) else []
            if isinstance(history, list):
                for entry in history[:8]:
                    if not isinstance(entry, Mapping):
                        continue
                    combo = str(entry.get("artist_combo_key") or "").strip()
                    key = str(entry.get("key_camelot") or "").strip().upper()
                    twist = str(entry.get("twist_id") or "").strip()
                    density = str(entry.get("melodic_density") or "").strip()
                    if combo:
                        recent_combos.append(combo)
                    if key:
                        recent_keys.append(key)
                    if twist:
                        recent_twists.append(twist)
                    if density:
                        recent_densities.append(density)

    snapshot = SystemIntelligenceSnapshot(
        cached_models=cached_models,
        available_loras=tuple(available_loras),
        modal_mtd_spend_usd=round(modal_mtd_spend, 4),
        modal_soft_cap_usd=modal_soft_cap,
        taste_stage=learned.confidence_stage,
        total_ratings=learned.total_ratings,
        positive_traits=tuple(learned.positive_traits[:6]),
        negative_avoidances=tuple(learned.negative_avoidances[:6]),
        recent_artist_combos=tuple(recent_combos[:6]),
        recent_keys=tuple(recent_keys[:6]),
        recent_twists=tuple(recent_twists[:6]),
        drive_input_files=tuple(str(f).strip() for f in drive_input_files if str(f).strip()),
        drive_reference_files=tuple(
            str(f).strip() for f in drive_reference_files if str(f).strip()
        ),
        recent_densities=tuple(recent_densities[:6]),
    )
    return snapshot, learned


def select_best_human_engine(
    *,
    preferred_engine: str = "auto",
    cached_models: Mapping[str, bool] | None = None,
    genre: TargetGenre = "uk_garage",
    learned_profile: LearnedProducerProfile | None = None,
    is_remix: bool = False,
) -> tuple[SynthEngineChoice, str]:
    """Choose the best cached neural engine optimized for human club fidelity (least AI sheen)."""
    pref = (preferred_engine or "auto").strip().lower()
    explicit_valid: tuple[SynthEngineChoice, ...] = (
        "ace_music_v1_flash",
        "lyria_4",
        "lyria_35",
        "ace_step_15_xl_sft",
        "humaneness_jukebox_12",
        "ace_step_15_xl",
    )
    cache = dict(cached_models or {})

    def _is_ready(eng: SynthEngineChoice) -> bool:
        if eng in ("lyria_4", "lyria_35"):
            return True
        if not cache:
            return True
        ck = _ENGINE_CACHE_KEYS.get(eng, "")
        return bool(cache.get(ck, False)) if ck else True

    if pref in explicit_valid:
        chosen_explicit: SynthEngineChoice = pref
        if _is_ready(chosen_explicit):
            return chosen_explicit, f"Explicitly requested `{chosen_explicit}` (verified ready)."

    # Check if learned producer profile strongly favors an organic engine for this genre.
    # Wave 43: Never let legacy AI-era Taste priors downgrade Create Original away from
    # ACE-Music V1 Flash (83.28 WildSongBench vs 66.89 XL-SFT) when Flash is cached & ready.
    if learned_profile is not None:
        gprior = learned_profile.for_genre(genre)
        if (
            gprior is not None
            and gprior.kept_count >= 3
            and gprior.preferred_engine in explicit_valid
        ):
            learned_eng: SynthEngineChoice = gprior.preferred_engine
            allow_learned = (
                is_remix
                or learned_eng == "ace_music_v1_flash"
                or not _is_ready("ace_music_v1_flash")
            )
            if allow_learned and _is_ready(learned_eng):
                return (
                    learned_eng,
                    f"Learned Taste Brain prefers `{learned_eng}` for `{genre}` "
                    f"({gprior.kept_count} kept winners).",
                )

    # Default Frontier Club-Fidelity hierarchy:
    # - Create Original: ACE-Music V1 Flash (#1 open-weight full-song & vocal model on
    #   WildSongBench 83.28, 48 kHz + --style real reference + Best-of-4 in ~100s)
    # - 100% MIT Commercial / Fallback: ACE-Step 1.5 XL Turbo (8-step + ScragVAE + Best-of-4)
    # - Audio-to-Audio Remix: ACE-Step 1.5 XL-SFT (48-step CFG + APG + ScragVAE)
    if not is_remix and _is_ready("ace_music_v1_flash"):
        return (
            "ace_music_v1_flash",
            "ACE-Music V1 Flash (#1 open-weight full-song & vocal model, 83.28 WSB, 48 kHz) "
            "selected for modern club structure, real-ref --style timbre, and Best-of-4 speed.",
        )
    if not is_remix and _is_ready("ace_step_15_xl"):
        return (
            "ace_step_15_xl",
            "ACE-Step 1.5 XL Turbo (8-step + ScragVAE + Best-of-4) selected for crisp transients "
            "and multi-candidate selection without 50-step SFT error accumulation.",
        )
    if _is_ready("ace_step_15_xl_sft"):
        return (
            "ace_step_15_xl_sft",
            "ACE-Step 1.5 XL-SFT (48-step CFG + APG + ScragVAE) selected for studio detail "
            "and audio-to-audio remix fidelity.",
        )
    if _is_ready("humaneness_jukebox_12"):
        return (
            "humaneness_jukebox_12",
            "LAION Humaneness-Jukebox 1.2 (MixGRPO + DPO) selected for organic human pocket.",
        )
    return (
        "ace_step_15_xl",
        "ACE-Step 1.5 XL Turbo selected as cached Modal L4 synthesis fallback.",
    )


def _lora_version_sort_key(name: str) -> tuple[int, int, str]:
    """Natural sort key prioritizing newest `booly_club_vN` personal taste LoRAs."""
    clean = str(name or "").strip()
    m = re.match(r"^booly_club_v(\d+)$", clean, flags=re.IGNORECASE)
    if m:
        return (2, int(m.group(1)), clean.lower())
    m_any = re.search(r"(\d+)$", clean)
    return (1, int(m_any.group(1)) if m_any else 0, clean.lower())


def select_latest_cached_taste_lora(
    available_loras: Sequence[str],
    *,
    engine: SynthEngineChoice,
    genre: TargetGenre = "uk_garage",
    learned_profile: LearnedProducerProfile | None = None,
    allow_ai_shortlist_lora: bool = False,
) -> tuple[str, float]:
    """Select a cached Taste LoRA while blocking AI-on-AI self-distillation collapse by default.

    Wave 43 Root-Cause Fix: `booly_club_v*` adapters were trained exclusively on earlier AI
    outputs (`AI_GENERATED_SHORTLIST_ONLY`), recursively pulling fresh generations back toward
    older AI timbre/2-step artifacts. They now require explicit `allow_ai_shortlist_lora=True`
    opt-in; only human-studio-provenance adapters (`studio_*` / `human_*`) auto-load by default.
    """
    if engine not in ("ace_step_15_xl_sft", "ace_step_15_xl"):
        return "", 0.0
    cleaned = [str(x).strip() for x in available_loras if str(x).strip()]
    if not cleaned:
        return "", 0.0

    candidates = (
        cleaned
        if allow_ai_shortlist_lora
        else [c for c in cleaned if not re.match(r"^booly_club_v\d+$", c, flags=re.IGNORECASE)]
    )
    if not candidates:
        return "", 0.0

    best = max(candidates, key=_lora_version_sort_key)
    is_booly_ver = bool(re.match(r"^booly_club_v\d+$", best, flags=re.IGNORECASE))
    if not is_booly_ver and learned_profile is not None:
        gprior = learned_profile.for_genre(genre)
        if gprior is not None and gprior.preferred_lora and gprior.preferred_lora in candidates:
            best = gprior.preferred_lora

    scale = 0.45 if genre in ("uk_garage", "speed_garage") else 0.40
    return best, scale


@dataclass(frozen=True)
class TrackProductionBrief:
    """Complete engineered track brief ready for Studio Workbench or Autonomous Autopilot."""

    brief_id: str
    created_utc: str
    mode: Literal["create_original", "remix"]
    target_genre: TargetGenre
    source_filename: str
    title_concept: str
    artist_inspirations: tuple[str, ...]
    artist_ids: tuple[str, ...]
    artist_combo_key: str
    custom_influences: tuple[str, ...]
    originality_twist_id: str
    originality_twist_label: str
    originality_twist_directive: str
    bpm: float
    key_camelot: str
    key_musical: str
    swing_pct: float
    vocal_style: VocalStyle
    engine: SynthEngineChoice
    engine_rationale: str
    remix_strength: float
    quality_mode: str
    club_humanizer: bool
    club_humanize_stems: bool
    dj_extended_mix: bool
    pre_clean_vocals: bool
    stemfx_transfer: bool
    reference_cluster: tuple[dict[str, Any], ...]
    describe_your_track_prompt: str
    scaps_prompt: str
    negative_prompt: str
    human_authenticity_notes: tuple[str, ...]
    llm_elevated: bool = False
    vocal_mode: VocalMode = "build_hook_only"
    melodic_density: MelodicDensity = "bass_hook_stabs"
    lora_adapter_name: str = ""
    lora_scale: float = 0.70

    def to_dict(self) -> dict[str, Any]:
        return {
            "brief_id": self.brief_id,
            "created_utc": self.created_utc,
            "mode": self.mode,
            "target_genre": self.target_genre,
            "source_filename": self.source_filename,
            "title_concept": self.title_concept,
            "artist_inspirations": list(self.artist_inspirations),
            "artist_ids": list(self.artist_ids),
            "artist_combo_key": self.artist_combo_key,
            "custom_influences": list(self.custom_influences),
            "originality_twist_id": self.originality_twist_id,
            "originality_twist_label": self.originality_twist_label,
            "originality_twist_directive": self.originality_twist_directive,
            "bpm": round(self.bpm, 1),
            "key_camelot": self.key_camelot,
            "key_musical": self.key_musical,
            "swing_pct": round(self.swing_pct, 1),
            "vocal_style": self.vocal_style,
            "vocal_mode": self.vocal_mode,
            "melodic_density": self.melodic_density,
            "engine": self.engine,
            "engine_rationale": self.engine_rationale,
            "lora_adapter_name": self.lora_adapter_name,
            "lora_scale": round(self.lora_scale, 2),
            "remix_strength": round(self.remix_strength, 2),
            "quality_mode": self.quality_mode,
            "club_humanizer": self.club_humanizer,
            "club_humanize_stems": self.club_humanize_stems,
            "dj_extended_mix": self.dj_extended_mix,
            "pre_clean_vocals": self.pre_clean_vocals,
            "stemfx_transfer": self.stemfx_transfer,
            "reference_cluster": list(self.reference_cluster),
            "describe_your_track_prompt": self.describe_your_track_prompt,
            "scaps_prompt": self.scaps_prompt,
            "negative_prompt": self.negative_prompt,
            "human_authenticity_notes": list(self.human_authenticity_notes),
            "llm_elevated": self.llm_elevated,
        }


def _stable_index(seed_text: str, length: int) -> int:
    if length <= 0:
        return 0
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % length


def _pick_artists_for_brief(
    catalog: ArtistDNACatalog,
    *,
    genre: TargetGenre,
    requested_artists: Sequence[str] = (),
    favorite_artists: Sequence[str] = (),
    recent_combos: Sequence[str] = (),
    seed_salt: str = "",
) -> tuple[list[ArtistDNAProfile], list[str]]:
    """Select 1-2 complementary artists with novelty rotation + custom-influence support."""
    picked: list[ArtistDNAProfile] = []
    custom_influences: list[str] = []

    def _add_raw(raw_list: Sequence[str]) -> None:
        for item in raw_list:
            clean = _scrub(item, max_len=80)
            if not clean:
                continue
            found = catalog.by_id(clean)
            if found is not None:
                if all(p.id != found.id for p in picked):
                    picked.append(found)
            else:
                if clean not in custom_influences:
                    custom_influences.append(clean)

    _add_raw(requested_artists)
    if picked:
        return picked[:2], custom_influences[:3]

    # Filter favorites matching genre first, else all genre artists
    pool: list[ArtistDNAProfile] = []
    if favorite_artists:
        for fav in favorite_artists:
            found = catalog.by_id(fav)
            if found is not None and found.genre == genre and all(p.id != found.id for p in pool):
                pool.append(found)
    if len(pool) < 2:
        for artist in catalog.for_genre(genre):
            if all(p.id != artist.id for p in pool):
                pool.append(artist)
    if not pool:
        pool = list(catalog.artists[:4])

    # Build candidate pairs (primary + secondary blend) avoiding recent_combos
    recent_set = {c.strip().lower() for c in recent_combos if c.strip()}
    candidate_pairs: list[tuple[ArtistDNAProfile, ArtistDNAProfile]] = []
    for i, a in enumerate(pool):
        for j, b in enumerate(pool):
            if j <= i:
                continue
            combo_key = "+".join(sorted((a.id, b.id)))
            if combo_key not in recent_set:
                candidate_pairs.append((a, b))

    if not candidate_pairs and len(pool) >= 2:
        candidate_pairs = [(pool[0], pool[1])]

    if candidate_pairs:
        idx = _stable_index(f"{genre}::{seed_salt}::{len(recent_combos)}", len(candidate_pairs))
        a, b = candidate_pairs[idx]
        return [a, b], custom_influences[:3]

    return [pool[0]], custom_influences[:3]


def _maybe_elevate_prompt_with_gemini(
    *,
    base_prompt: str,
    genre: TargetGenre,
    bpm: float,
    key_musical: str,
    swing_pct: float,
    twist_directive: str,
    artist_names_to_ban: Sequence[str],
    melodic_density: MelodicDensity = "bass_hook_stabs",
    vocal_mode: VocalMode = "build_hook_only",
    env: Mapping[str, str] | None = None,
    gemini_client: Any | None = None,
) -> tuple[str, bool]:
    """Optionally polish the brief via Gemini 3.5 Flash Lite (strictly zero artist names)."""
    source_env = env if env is not None else os.environ
    api_key = str(source_env.get("GEMINI_API_KEY") or "").strip()
    if not api_key and gemini_client is None:
        return base_prompt, False

    density_spec = get_melodic_density_spec(melodic_density)
    vocal_spec = get_vocal_mode_spec(vocal_mode)
    melodic_instruction = (
        "STRICTLY RAW PERCUSSIVE GROOVE: Do NOT mention Rhodes chords, piano chords, pads, "
        "chord progressions, or synth leads! Focus 100% on drums, mono sub-bass, mid-bass bite, "
        "percussive hits, negative space, and 1-bar pre-drop cutout tension."
        if melodic_density == "percussive_raw"
        else (
            "BASS-LED WITH DRY STACCATO STABS: Let the bassline carry the hook with only brief "
            "dry rhythmic off-beat stabs (NO lush pads or melodic pop progressions)."
            if melodic_density == "bass_hook_stabs"
            else (
                "Balance warm minor-9th Rhodes/Juno chords with tight swung club drums "
                "and deep sub."
            )
        )
    )
    system_prompt = (
        "You are an elite London & Ibiza club music executive producer writing a concise, "
        "vivid 1-paragraph track blueprint (<= 440 chars) for a studio neural synthesizer. "
        "Make it sound unmistakably HUMAN-MADE like a vinyl club white-label record: concrete drum "
        "kit, micro-timing swing, analog bass texture, negative space, 1-bar pre-drop fakeout, "
        "and dynamic Drop 1 -> Breakdown -> Drop 2 switch-up. "
        f"{melodic_instruction} Vocal policy: {vocal_spec.caption_directive}. "
        "HARD RULES: NEVER mention any real artist name, song title, or record label. "
        "NEVER use generic buzzwords like 'epic', 'cinematic', 'AI', or 'masterpiece'. "
        "Return ONLY the refined single-paragraph prompt text."
    )
    user_prompt = (
        f"Genre: {genre.replace('_', ' ')} | {bpm:.1f} BPM | "
        f"{key_musical} | {swing_pct:.1f}% swing | Density: {density_spec.label} | "
        f"Vocals: {vocal_spec.label}.\n"
        f"Originality twist: {twist_directive}\n"
        f"Draft sonic blueprint: {base_prompt}"
    )

    try:
        client = gemini_client
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"{system_prompt}\n\n{user_prompt}",
        )
        raw_text = str(getattr(response, "text", "") or "").strip()
        if len(raw_text) >= 60:
            cleaned = _strip_artist_names(
                _scrub_clean_boundary(raw_text, max_len=500), artist_names_to_ban
            )
            if density_spec.strip_melodic_terms:
                cleaned = strip_melodic_chords_from_caption(cleaned) or cleaned
            if len(cleaned) >= 60:
                return cleaned, True
    except Exception:
        pass
    return base_prompt, False


def plan_director_brief(
    *,
    target_genre: str = "uk_garage",
    mode: Literal["create_original", "remix"] = "create_original",
    source_filename: str = "",
    requested_artists: Sequence[str] = (),
    favorite_artists: Sequence[str] = (),
    custom_vibe_note: str = "",
    vocal_style: VocalStyle | None = None,
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    preferred_engine: str = "auto",
    quality_mode: str = "studio",
    seed_salt: str = "",
    use_gemini: bool = True,
    catalog: ArtistDNACatalog | None = None,
    snapshot: SystemIntelligenceSnapshot | None = None,
    learned_profile: LearnedProducerProfile | None = None,
    base_profile: ProducerTasteProfile | None = None,
    env: Mapping[str, str] | None = None,
    gemini_client: Any | None = None,
) -> TrackProductionBrief:
    """Synthesize a unique, anti-AI, artist-DNA-engineered TrackProductionBrief."""
    resolved_catalog = catalog if catalog is not None else load_artist_dna_catalog()
    resolved_base = base_profile if base_profile is not None else load_producer_taste_profile()
    if snapshot is None or learned_profile is None:
        loaded_snap, loaded_learned = load_system_intelligence()
        resolved_snap = snapshot if snapshot is not None else loaded_snap
        resolved_learned = learned_profile if learned_profile is not None else loaded_learned
    else:
        resolved_snap = snapshot
        resolved_learned = learned_profile

    genre = _normalize_genre(target_genre)
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    salt = seed_salt or now_iso[:16]

    picked_artists, custom_influences = _pick_artists_for_brief(
        resolved_catalog,
        genre=genre,
        requested_artists=requested_artists,
        favorite_artists=favorite_artists,
        recent_combos=resolved_snap.recent_artist_combos,
        seed_salt=salt,
    )
    primary = picked_artists[0]
    secondary = picked_artists[1] if len(picked_artists) > 1 else None
    combo_key = "+".join(sorted(a.id for a in picked_artists))

    # Resolve Melodic Density & Vocal Mode from Hit-Track DNA + Artist Defaults + Novelty Rotation
    resolved_density: MelodicDensity = resolve_melodic_density(
        explicit_density=melodic_density,
        creative_prompt=custom_vibe_note,
        target_genre=genre,
        artist_default=primary.default_melodic_density or None,
        recent_densities=resolved_snap.recent_densities,
        seed_salt=f"{combo_key}::{salt}",
    )
    density_spec = get_melodic_density_spec(resolved_density)

    explicit_vocal_input = vocal_mode or (vocal_style if vocal_style is not None else None)
    resolved_vocal_mode: VocalMode = resolve_vocal_mode(
        explicit_mode=explicit_vocal_input,
        creative_prompt=custom_vibe_note,
        target_genre=genre,
        artist_default=primary.default_vocal_mode or None,
        seed_salt=f"{combo_key}::{salt}",
    )
    resolved_vocal: VocalStyle = vocal_style if vocal_style is not None else resolved_vocal_mode

    # Pick a fresh Originality Twist (avoiding chord twists when `percussive_raw` is active)
    recent_twists = set(resolved_snap.recent_twists)
    twist_candidates = list(resolved_catalog.originality_twists)
    if resolved_density == "percussive_raw":
        non_chord_twists = [
            t for t in twist_candidates if t.id not in ("dub_chord_echo", "poly_organ_counter")
        ]
        if non_chord_twists:
            twist_candidates = non_chord_twists
    fresh_twists = [t for t in twist_candidates if t.id not in recent_twists]
    twist_pool = fresh_twists or twist_candidates
    twist = twist_pool[_stable_index(f"{combo_key}::{salt}::twist", len(twist_pool))]

    # Pick a fresh Camelot key from the artists' sweet spots
    key_candidates: list[str] = []
    for art in picked_artists:
        for k in art.preferred_keys:
            if k not in key_candidates:
                key_candidates.append(k)
    recent_keys = set(resolved_snap.recent_keys)
    fresh_keys = [k for k in key_candidates if k not in recent_keys]
    key_pool = fresh_keys or key_candidates or ["5A", "8A"]
    key_camelot = key_pool[_stable_index(f"{combo_key}::{salt}::key", len(key_pool))]
    key_musical = camelot_to_musical_key(key_camelot)

    # Blend BPM & micro-timing swing from artists + learned producer priors
    bpm_vals = [a.sweet_bpm for a in picked_artists]
    swing_vals = [a.swing_pct for a in picked_artists]
    genre_priors = resolved_learned.for_genre(genre)
    if (
        genre_priors is not None
        and genre_priors.target_bpm is not None
        and genre_priors.kept_count >= 2
    ):
        bpm_vals.append(float(genre_priors.target_bpm))
    if (
        genre_priors is not None
        and genre_priors.target_swing_pct is not None
        and genre_priors.kept_count >= 2
    ):
        swing_vals.append(float(genre_priors.target_swing_pct))
    bpm_win = resolved_base.bpm_window_for(genre)
    bpm = round(
        max(bpm_win.min_bpm, min(bpm_win.max_bpm, sum(bpm_vals) / max(1, len(bpm_vals)))),
        1,
    )
    swing_pct = round(max(50.0, min(64.0, sum(swing_vals) / max(1, len(swing_vals)))), 1)

    # Choose highest-fidelity cached engine
    is_remix = mode == "remix" and bool(source_filename.strip())
    engine, engine_rationale = select_best_human_engine(
        preferred_engine=preferred_engine,
        cached_models=resolved_snap.cached_models,
        genre=genre,
        learned_profile=resolved_learned,
        is_remix=is_remix,
    )

    # Compose pure-physics sonic DNA brief (ZERO artist names; strict melodic restraint!)
    drum_layer = (
        f"{primary.drum_dna}; blended with {secondary.drum_dna}"
        if secondary is not None
        else primary.drum_dna
    )
    bass_layer = (
        f"{primary.bass_dna}; Drop 2 texture inspired by {secondary.bass_dna}"
        if secondary is not None
        else primary.bass_dna
    )
    mix_layer = primary.mix_texture
    vocal_layer = _VOCAL_STYLE_DIRECTIVES.get(
        resolved_vocal_mode,
        _VOCAL_STYLE_DIRECTIVES.get(resolved_vocal, primary.vocal_dna),
    )

    groove_directive = (
        resolved_catalog.human_groove_directives[
            _stable_index(
                f"{combo_key}::{salt}::groove",
                len(resolved_catalog.human_groove_directives),
            )
        ]
        if resolved_catalog.human_groove_directives
        else "Unquantized micro-timing swing, tight centered low end, warm analog bus saturation"
    )

    bpm_int = round(bpm)
    swing_feel = (
        "bouncy 4x4 four-on-the-floor kick with swung 16th-note top percussion pocket"
        if swing_pct >= 55.5
        else (
            "tight 4x4 club kick with subtly swung offbeat hats"
            if swing_pct >= 52.0
            else "tight locked 4x4 club pocket"
        )
    )
    prompt_segments: list[str] = [
        (
            f"Modern 2026 upbeat 4x4 {genre.replace('_', ' ')} club record around "
            f"{bpm_int} BPM in {key_musical} with a {swing_feel}."
        ),
        f"Drums: {drum_layer}.",
        f"Bass: {bass_layer}.",
    ]
    if resolved_density == "percussive_raw":
        prompt_segments.append(f"Groove Discipline: {density_spec.caption_directive}.")
    else:
        # Never stack two separate chord layers — keep harmonic restraint tight!
        chord_layer = primary.chord_synth_dna
        prompt_segments.append(f"Harmonic Pocket ({density_spec.label}): {chord_layer}.")

    from packages.orchestrator.groove_analyzer import get_groove_blueprint

    groove_bp = get_groove_blueprint(genre)
    prompt_segments.extend(
        [
            f"Vocals: {vocal_layer}.",
            f"Originality Twist: {twist.directive}. {groove_bp.booly_signature_twist}",
            f"Mix & Feel: {mix_layer}; {groove_directive}.",
        ]
    )
    if custom_vibe_note.strip():
        prompt_segments.insert(1, f"Producer Direction: {_scrub(custom_vibe_note, max_len=180)}.")

    banned_names = [*resolved_catalog.all_artist_names(), *custom_influences]
    raw_describe_prompt = _strip_artist_names(" ".join(prompt_segments), banned_names)
    if density_spec.strip_melodic_terms:
        raw_describe_prompt = (
            strip_melodic_chords_from_caption(raw_describe_prompt) or raw_describe_prompt
        )
    raw_describe_prompt = _scrub_clean_boundary(raw_describe_prompt, max_len=560)

    llm_elevated = False
    if use_gemini:
        raw_describe_prompt, llm_elevated = _maybe_elevate_prompt_with_gemini(
            base_prompt=raw_describe_prompt,
            genre=genre,
            bpm=bpm,
            key_musical=key_musical,
            swing_pct=swing_pct,
            twist_directive=twist.directive,
            artist_names_to_ban=banned_names,
            melodic_density=resolved_density,
            vocal_mode=resolved_vocal_mode,
            env=env,
            gemini_client=gemini_client,
        )

    # Compile full 3-block SCAPs blueprint enriched with Learned Taste Brain + Hit DNA!
    compiled = compile_taste_scaps_prompt(
        target_genre=genre,
        creative_prompt=raw_describe_prompt,
        cluster_dna={
            "target_bpm": bpm,
            "target_key_camelot": key_camelot,
            "target_key_musical": key_musical,
            "target_swing_ratio": swing_pct,
        },
        cluster_blueprint=f"Arrangement: {primary.arrangement_arc}. {twist.directive}.",
        learned_profile=resolved_learned,
        base_profile=resolved_base,
        auto_apply_taste=True,
        available_loras=resolved_snap.available_loras,
        lyrics="[Instrumental]" if resolved_vocal_mode == "instrumental_dub" else "",
        vocal_mode=resolved_vocal_mode,
        melodic_density=resolved_density,
    )
    scaps_clean = _strip_artist_names(compiled.scaps_prompt, banned_names)

    # Combine anti-dubstep/anti-2-step genre exclusions FIRST so they never truncate at 480 chars
    neg_parts = [
        p.strip()
        for p in (compiled.negative_prompt, resolved_catalog.global_negative_prompt)
        if p and p.strip()
    ]
    negative_prompt = _scrub(", ".join(dict.fromkeys(neg_parts)), max_len=480)

    # Auto-pair matching reference files from Drive `/References` if available
    ref_cluster: list[dict[str, Any]] = []
    if resolved_snap.drive_reference_files:
        top_refs = _select_genre_matching_references(resolved_snap.drive_reference_files, genre)
        if top_refs:
            weight = round(1.0 / max(1, len(top_refs)), 2)
            ref_cluster = [{"filename": name, "weight": weight} for name in top_refs]

    # Resolve remix_strength & finishing chain
    remix_strength = 0.68
    if genre_priors is not None and genre_priors.optimal_remix_strength is not None:
        remix_strength = round(max(0.35, min(0.88, float(genre_priors.optimal_remix_strength))), 2)
    elif is_remix:
        remix_strength = 0.72  # Bold transformation so critic never flags timid_remix

    pre_clean_vocals = bool(
        is_remix
        or (genre_priors is not None and genre_priors.recommended_pre_clean_vocals)
        or "vocal bleed" in {a.lower() for a in resolved_snap.negative_avoidances}
    )
    stemfx_transfer = bool(ref_cluster)

    # Human-readable studio concept title (internal metadata only; never sent to synth)
    insp_label = " x ".join(a.name for a in picked_artists)
    title_concept = (
        f"{genre.replace('_', ' ').title()} · {insp_label} DNA ({key_camelot} · {bpm:.0f} BPM)"
    )
    seed_hash = hashlib.sha256(f"{now_iso}:{combo_key}:{key_camelot}:{salt}".encode()).hexdigest()
    brief_id = f"dir-{seed_hash[:12]}"

    authenticity_notes: tuple[str, ...] = (
        f"Engine: {engine} - {engine_rationale}",
        (
            f"Hit Structure DNA: density={resolved_density} ({density_spec.label}), "
            f"vocals={resolved_vocal_mode} ({get_vocal_mode_spec(resolved_vocal_mode).label})."
        ),
        (
            "4-Stem Meta Stem Fission Club Humanizer ON: real kick-triggered sidechain ducking, "
            "6-14 kHz shimmer tame, 210-420 Hz mud carve, analog warmth >130 Hz."
        ),
        (
            "16-Bar Beat-Locked DJ Extended Club Mix ON: clean intro/outro phrasing + "
            "5 Serato hotcues (Intro, Drop 1, Breakdown, Drop 2, Outro)."
        ),
        f"Originality Guard: {twist.label} - zero artist names injected into synthesis prompt.",
    )

    auto_lora_name, auto_lora_scale = select_latest_cached_taste_lora(
        resolved_snap.available_loras,
        engine=engine,
        genre=genre,
        learned_profile=resolved_learned,
    )
    if auto_lora_name:
        authenticity_notes = (
            *authenticity_notes,
            (
                f"Personal Taste LoRA Active: `{auto_lora_name}` (scale={auto_lora_scale:.2f}, "
                "copyright-clean AI Shortlist provenance)."
            ),
        )

    return TrackProductionBrief(
        brief_id=brief_id,
        created_utc=now_iso,
        mode="remix" if is_remix else "create_original",
        target_genre=genre,
        source_filename=source_filename.strip() if is_remix else "",
        title_concept=title_concept,
        artist_inspirations=tuple(a.name for a in picked_artists),
        artist_ids=tuple(a.id for a in picked_artists),
        artist_combo_key=combo_key,
        custom_influences=tuple(custom_influences),
        originality_twist_id=twist.id,
        originality_twist_label=twist.label,
        originality_twist_directive=twist.directive,
        bpm=bpm,
        key_camelot=key_camelot,
        key_musical=key_musical,
        swing_pct=swing_pct,
        vocal_style=resolved_vocal,
        engine=engine,
        engine_rationale=engine_rationale,
        remix_strength=remix_strength,
        quality_mode=(
            str(quality_mode).strip().lower()
            if str(quality_mode or "").strip().lower() in ("fast", "studio", "master")
            else "studio"
        ),
        club_humanizer=True,
        club_humanize_stems=is_remix,
        dj_extended_mix=True,
        pre_clean_vocals=pre_clean_vocals,
        stemfx_transfer=stemfx_transfer,
        reference_cluster=tuple(ref_cluster),
        describe_your_track_prompt=raw_describe_prompt,
        scaps_prompt=scaps_clean,
        negative_prompt=negative_prompt,
        human_authenticity_notes=authenticity_notes,
        llm_elevated=llm_elevated,
        vocal_mode=resolved_vocal_mode,
        melodic_density=resolved_density,
        lora_adapter_name=auto_lora_name,
        lora_scale=auto_lora_scale,
    )


@dataclass(frozen=True)
class DirectorRunConfig:
    """Bounded configuration for an end-to-end Autonomous Producer Director session."""

    mode: DirectorMode = "originals_only"
    genres: tuple[TargetGenre, ...] = ("uk_garage", "tech_house")
    favorite_artists: tuple[str, ...] = ()
    requested_artists: tuple[str, ...] = ()
    source_filename: str = ""
    custom_vibe_note: str = ""
    vocal_mode: str = "auto"
    melodic_density: str = "auto"
    preferred_engine: str = "auto"
    quality_mode: str = "studio"
    target_tracks: int = 2
    max_attempts: int = 3
    pass_score_threshold: float = 8.5
    session_budget_cap_usd: float = 1.25
    strict_neural: bool = True
    rights_attestation_confirmed: bool = False
    is_private_unreleased: bool = False
    club_humanize_stems: bool = False
    dj_extended_mix: bool = True
    use_gemini_briefs: bool = True
    director_state_path: Path = DEFAULT_DIRECTOR_STATE_PATH
    model_cache_path: Path = DEFAULT_MODEL_CACHE_STATUS_PATH
    digest_path: Path = DEFAULT_AUTOPILOT_DIGEST_PATH
    taste_memory_path: Path = DEFAULT_TASTE_MEMORY_JSON_PATH
    learned_profile_path: Path = DEFAULT_LEARNED_PROFILE_PATH
    summary_path: Path = Path("SUMMARY.md")
    latest_status_path: Path = DEFAULT_LATEST_STATUS_PATH
    run_history_path: Path = DEFAULT_RUN_HISTORY_PATH


@dataclass(frozen=True)
class DirectorSessionResult:
    """Structured result from an end-to-end Autonomous Producer Director session."""

    director_session_id: str
    status: str
    halt_reason: str | None
    planned_briefs: list[dict[str, Any]]
    shortlist_winners: list[dict[str, Any]]
    total_session_spend_usd: float
    director_state_path: Path
    summary_path: Path


def _save_director_state(
    path: Path,
    *,
    session_record: Mapping[str, Any],
    brief_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Persist secret-free `docs/director_state.json` (latest 30 brief entries)."""
    existing: dict[str, Any] = {}
    if path.is_file():
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw

    raw_hist = existing.get("history")
    prev_history: list[Any] = raw_hist if isinstance(raw_hist, list) else []
    merged_history = [*list(brief_records), *prev_history][:MAX_DIRECTOR_HISTORY]

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "updated_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "last_session": dict(session_record),
        "total_sessions_run": int(existing.get("total_sessions_run", 0)) + 1,
        "total_winners_shortlisted": int(existing.get("total_winners_shortlisted", 0))
        + len(session_record.get("shortlist_winners") or []),
        "history": merged_history,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _render_director_summary(
    *,
    session_id: str,
    status: str,
    halt_reason: str | None,
    briefs: Sequence[TrackProductionBrief],
    winners: Sequence[Mapping[str, Any]],
    total_spend: float,
    budget_cap: float,
) -> str:
    lines = [
        "# Booly Audio — Autonomous Producer Director Report",
        "",
        f"- **Director Session ID:** `{session_id}`",
        f"- **Status:** `{status}`" + (f" (`{halt_reason}`)" if halt_reason else ""),
        f"- **Tracks Planned:** `{len(briefs)}` · **Shortlist Winners:** `{len(winners)}`",
        f"- **Session Spend:** `${total_spend:.2f} / ${budget_cap:.2f}`",
        "",
        "## Engineered Track Briefs",
    ]
    for idx, brief in enumerate(briefs, start=1):
        lines.append(
            f"{idx}. **{brief.title_concept}** - `{brief.mode}` · Engine `{brief.engine}` · "
            f"Twist: *{brief.originality_twist_label}* (`club_humanizer=ON`, "
            f"`4-stem_sidechain={brief.club_humanize_stems}`, "
            f"`16bar_dj_mix={brief.dj_extended_mix}`)"
        )
        lines.append(f"   > {brief.describe_your_track_prompt}")
    lines.append("")
    lines.append("## Shortlist Winners (`Audio-swarm/Shortlist`)")
    if not winners:
        lines.append("- _No tracks cleared the harsh 5-axis + TuneJury pass bar this cycle._")
    else:
        for w in winners:
            score_val = float(w.get("overall_score", 0.0))
            lines.append(
                f"- **{w.get('filename', 'track')}** - Score `{score_val:.2f}/10` "
                f"(Attempt #{w.get('attempt', 1)})"
            )
    return "\n".join(lines) + "\n"


def run_director_session(
    config: DirectorRunConfig,
    *,
    catalog: ArtistDNACatalog | None = None,
    attempt_executor: AttemptExecutor | None = None,
    critic_evaluator: CriticEvaluator | None = None,
    drive_client: GoogleDriveBYOSClient | None = None,
    env: Mapping[str, str] | None = None,
    gemini_client: Any | None = None,
    override_mtd_modal_spend_usd: float | None = None,
) -> DirectorSessionResult:
    """Execute a complete end-to-end Autonomous Producer Director session."""
    resolved_catalog = catalog if catalog is not None else load_artist_dna_catalog()
    base_profile = load_producer_taste_profile()
    target_tracks = max(1, min(3, int(config.target_tracks)))
    max_attempts = max(1, min(5, int(config.max_attempts)))
    budget_cap = max(0.25, min(5.0, float(config.session_budget_cap_usd)))
    session_id = f"director-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"

    source_env: Mapping[str, str] = env if env is not None else os.environ

    # Auto-resolve live GoogleDriveBYOSClient only when running live (not unit-test mocks)
    resolved_drive_client = drive_client
    if (
        resolved_drive_client is None
        and attempt_executor is None
        and all(
            (source_env.get(k) or "").strip()
            for k in ("GDRIVE_CLIENT_ID", "GDRIVE_CLIENT_SECRET", "GDRIVE_REFRESH_TOKEN")
        )
    ):
        with contextlib.suppress(Exception):
            resolved_drive_client = GoogleDriveBYOSClient.from_env(source_env)

    # Discover optional Drive `/Input` & `/References` tracks when live client is provided
    drive_inputs: list[str] = []
    drive_refs: list[str] = []
    if resolved_drive_client is not None:
        with contextlib.suppress(Exception):
            drive_inputs = [f.name for f in resolved_drive_client.list_input_tracks()]
        with contextlib.suppress(Exception):
            ref_id = resolved_drive_client.resolve_references_folder_id(create_if_missing=False)
            if ref_id:
                drive_refs = [f.name for f in resolved_drive_client.list_folder_tracks(ref_id)]

    snapshot, learned = load_system_intelligence(
        model_cache_path=config.model_cache_path,
        taste_memory_path=config.taste_memory_path,
        learned_profile_path=config.learned_profile_path,
        run_history_path=config.run_history_path,
        director_state_path=config.director_state_path,
        drive_input_files=drive_inputs,
        drive_reference_files=drive_refs,
    )

    genres_cycle: list[TargetGenre] = [
        _normalize_genre(g) for g in (config.genres or ("uk_garage", "tech_house"))
    ]

    # Plan all track briefs up front while mutating local novelty trackers so tracks in the
    # same session never duplicate artist blends, keys, densities, or originality twists.
    planned_briefs: list[TrackProductionBrief] = []
    rolling_combos = list(snapshot.recent_artist_combos)
    rolling_keys = list(snapshot.recent_keys)
    rolling_twists = list(snapshot.recent_twists)
    rolling_densities = list(snapshot.recent_densities)

    for idx in range(target_tracks):
        genre = genres_cycle[idx % len(genres_cycle)]
        use_remix = False
        src_file = ""
        if config.mode == "remixes_only":
            src_file = config.source_filename.strip() or (
                drive_inputs[idx % len(drive_inputs)] if drive_inputs else ""
            )
            use_remix = bool(src_file)
        elif (
            config.mode == "mixed_auto"
            and (config.source_filename.strip() or drive_inputs)
            and (idx % 2 == 1 or config.source_filename.strip())
        ):
            src_file = config.source_filename.strip() or drive_inputs[idx % len(drive_inputs)]
            use_remix = bool(src_file)

        step_snap = SystemIntelligenceSnapshot(
            cached_models=snapshot.cached_models,
            available_loras=snapshot.available_loras,
            modal_mtd_spend_usd=snapshot.modal_mtd_spend_usd,
            modal_soft_cap_usd=snapshot.modal_soft_cap_usd,
            taste_stage=snapshot.taste_stage,
            total_ratings=snapshot.total_ratings,
            positive_traits=snapshot.positive_traits,
            negative_avoidances=snapshot.negative_avoidances,
            recent_artist_combos=tuple(rolling_combos[:8]),
            recent_keys=tuple(rolling_keys[:8]),
            recent_twists=tuple(rolling_twists[:8]),
            drive_input_files=snapshot.drive_input_files,
            drive_reference_files=snapshot.drive_reference_files,
            recent_densities=tuple(rolling_densities[:8]),
        )

        brief = plan_director_brief(
            target_genre=genre,
            mode="remix" if use_remix else "create_original",
            source_filename=src_file,
            requested_artists=config.requested_artists if idx == 0 else (),
            favorite_artists=config.favorite_artists,
            custom_vibe_note=config.custom_vibe_note,
            vocal_mode=config.vocal_mode,
            melodic_density=config.melodic_density,
            preferred_engine=config.preferred_engine,
            quality_mode=config.quality_mode,
            seed_salt=f"{session_id}::{idx}",
            use_gemini=config.use_gemini_briefs,
            catalog=resolved_catalog,
            snapshot=step_snap,
            learned_profile=learned,
            base_profile=base_profile,
            env=env,
            gemini_client=gemini_client,
        )
        planned_briefs.append(brief)
        rolling_combos.insert(0, brief.artist_combo_key)
        rolling_keys.insert(0, brief.key_camelot)
        rolling_twists.insert(0, brief.originality_twist_id)
        rolling_densities.insert(0, brief.melodic_density)

    # Execute each planned brief through the bounded Autopilot Critic loop with shared budget
    total_spend_usd = 0.0
    all_winners: list[dict[str, Any]] = []
    history_entries: list[dict[str, Any]] = []
    final_status = "completed"
    halt_reason: str | None = None
    escalate_engine: SynthEngineChoice | None = None

    for brief in planned_briefs:
        remaining_budget = round(budget_cap - total_spend_usd, 4)
        if remaining_budget <= 0.0:
            final_status = "halted_budget"
            halt_reason = (
                f"director_session_budget_reached: ${total_spend_usd:.2f} >= ${budget_cap:.2f}"
            )
            break

        active_engine: SynthEngineChoice = escalate_engine or brief.engine
        active_lora_name, active_lora_scale = (
            (brief.lora_adapter_name, brief.lora_scale)
            if active_engine == brief.engine and brief.lora_adapter_name
            else select_latest_cached_taste_lora(
                snapshot.available_loras,
                engine=active_engine,
                genre=brief.target_genre,
                learned_profile=learned,
            )
        )
        ap_cfg = AutopilotSessionConfig(
            filenames=(brief.source_filename,),
            target_genre=brief.target_genre,
            engine=active_engine,
            target_tracks=1,
            max_attempts=max_attempts,
            pass_score_threshold=float(config.pass_score_threshold),
            session_budget_cap_usd=remaining_budget,
            strict_neural=bool(config.strict_neural),
            rights_attestation_confirmed=bool(config.rights_attestation_confirmed),
            is_private_unreleased=bool(config.is_private_unreleased),
            creative_prompt=brief.describe_your_track_prompt,
            initial_remix_strength=brief.remix_strength,
            reference_cluster_json=json.dumps(list(brief.reference_cluster)),
            lora_adapter_name=active_lora_name,
            lora_scale=active_lora_scale,
            auto_serato_hotcues=True,
            pre_clean_vocals=brief.pre_clean_vocals,
            quality_mode=brief.quality_mode,
            stemfx_transfer=brief.stemfx_transfer,
            club_humanizer=True,
            club_humanize_stems=bool(config.club_humanize_stems),
            dj_extended_mix=bool(config.dj_extended_mix),
            vocal_mode=brief.vocal_mode,
            melodic_density=brief.melodic_density,
            target_bpm=float(brief.bpm) if float(brief.bpm or 0.0) > 0.0 else None,
            summary_path=config.summary_path,
            digest_path=config.digest_path,
            latest_status_path=config.latest_status_path,
            run_history_path=config.run_history_path,
            taste_memory_path=config.taste_memory_path,
        )

        ap_res: AutopilotSessionResult = run_autopilot_session(
            ap_cfg,
            attempt_executor=attempt_executor,
            critic_evaluator=critic_evaluator,
            drive_client=resolved_drive_client,
            env=env,
            gemini_client=gemini_client,
            modal_monthly_spend_usd=(
                (override_mtd_modal_spend_usd + total_spend_usd)
                if override_mtd_modal_spend_usd is not None
                else None
            ),
        )
        run_spend = float(ap_res.digest.get("session_spend_usd", 0.0))
        total_spend_usd = round(total_spend_usd + run_spend, 4)

        for winner in ap_res.shortlist_winners:
            enriched = dict(winner)
            enriched["director_brief_id"] = brief.brief_id
            enriched["title_concept"] = brief.title_concept
            enriched["artist_inspirations"] = list(brief.artist_inspirations)
            enriched["originality_twist"] = brief.originality_twist_label
            enriched["vocal_mode"] = brief.vocal_mode
            enriched["melodic_density"] = brief.melodic_density
            all_winners.append(enriched)

        # AI-Tell Auto-Escalation: if metallic_artifacts hit on turbo, escalate next brief
        tracks_meta = list(ap_res.digest.get("tracks") or [])
        best_score = max((float(t.get("best_score", 0.0)) for t in tracks_meta), default=0.0)
        flagged_metallic = any(
            "metallic_artifacts" in (att.get("hard_red_flags") or [])
            for t in tracks_meta
            for att in (t.get("attempts") or [])
        )
        if flagged_metallic and active_engine == "ace_step_15_xl":
            if snapshot.cached_models.get("ace_step_xl_sft", True):
                escalate_engine = "ace_step_15_xl_sft"
            elif snapshot.cached_models.get("humaneness_jukebox_12", True):
                escalate_engine = "humaneness_jukebox_12"

        history_entries.append(
            {
                "brief_id": brief.brief_id,
                "created_utc": brief.created_utc,
                "mode": brief.mode,
                "target_genre": brief.target_genre,
                "title_concept": brief.title_concept,
                "artist_inspirations": list(brief.artist_inspirations),
                "artist_combo_key": brief.artist_combo_key,
                "originality_twist_id": brief.originality_twist_id,
                "originality_twist_label": brief.originality_twist_label,
                "vocal_mode": brief.vocal_mode,
                "melodic_density": brief.melodic_density,
                "bpm": brief.bpm,
                "key_camelot": brief.key_camelot,
                "engine_used": active_engine,
                "status": ap_res.status,
                "best_score": round(best_score, 2),
                "shortlisted": bool(ap_res.shortlist_winners),
                "spend_usd": round(run_spend, 4),
                "describe_your_track_prompt": brief.describe_your_track_prompt,
            }
        )

        if ap_res.status in ("halted_modal_cap", "halted_strict_neural"):
            final_status = ap_res.status
            halt_reason = ap_res.halt_reason
            break
        if ap_res.status == "halted_budget":
            final_status = "halted_budget"
            halt_reason = ap_res.halt_reason
            break

    if final_status == "completed" and not all_winners:
        final_status = "partial"

    session_record = {
        "director_session_id": session_id,
        "status": final_status,
        "halt_reason": halt_reason,
        "mode": config.mode,
        "genres": list(genres_cycle),
        "target_tracks": target_tracks,
        "total_session_spend_usd": round(total_spend_usd, 4),
        "session_budget_cap_usd": round(budget_cap, 2),
        "planned_briefs": [b.to_dict() for b in planned_briefs],
        "shortlist_winners": all_winners,
    }
    _save_director_state(
        config.director_state_path,
        session_record=session_record,
        brief_records=history_entries,
    )

    summary_md = _render_director_summary(
        session_id=session_id,
        status=final_status,
        halt_reason=halt_reason,
        briefs=planned_briefs,
        winners=all_winners,
        total_spend=total_spend_usd,
        budget_cap=budget_cap,
    )
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.write_text(summary_md, encoding="utf-8")

    return DirectorSessionResult(
        director_session_id=session_id,
        status=final_status,
        halt_reason=halt_reason,
        planned_briefs=[b.to_dict() for b in planned_briefs],
        shortlist_winners=all_winners,
        total_session_spend_usd=round(total_spend_usd, 4),
        director_state_path=config.director_state_path,
        summary_path=config.summary_path,
    )


def _parse_bool(raw: str) -> bool:
    return str(raw or "").strip().lower() in ("1", "true", "yes", "on")


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in str(raw or "").split(",") if item.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m packages.orchestrator.producer_director",
        description="Booly Audio Autonomous Executive Producer Director",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalog", help="Print UKG/House Artist DNA catalog JSON")

    plan_p = sub.add_parser("plan", help="Generate a human-engineered TrackProductionBrief JSON")
    plan_p.add_argument("--genre", default="uk_garage")
    plan_p.add_argument("--mode", choices=("create_original", "remix"), default="create_original")
    plan_p.add_argument("--filename", default="")
    plan_p.add_argument("--artists", default="")
    plan_p.add_argument("--favorites", default="")
    plan_p.add_argument("--vibe", default="")
    plan_p.add_argument("--vocal-style", default="")
    plan_p.add_argument("--vocal-mode", default="auto")
    plan_p.add_argument("--melodic-density", default="auto")
    plan_p.add_argument("--engine", default="auto")
    plan_p.add_argument("--quality-mode", choices=("fast", "studio", "master"), default="studio")
    plan_p.add_argument("--no-gemini", action="store_true")

    run_p = sub.add_parser("run", help="Run an end-to-end Autonomous Producer Director session")
    run_p.add_argument(
        "--mode",
        choices=("originals_only", "remixes_only", "mixed_auto"),
        default="originals_only",
    )
    run_p.add_argument("--genres", default="uk_garage,tech_house")
    run_p.add_argument("--favorites", default="")
    run_p.add_argument("--artists", default="")
    run_p.add_argument("--filename", default="")
    run_p.add_argument("--vibe", default="")
    run_p.add_argument("--vocal-mode", default="auto")
    run_p.add_argument("--melodic-density", default="auto")
    run_p.add_argument("--engine", default="auto")
    run_p.add_argument("--quality-mode", choices=("fast", "studio", "master"), default="studio")
    run_p.add_argument("--target-tracks", type=int, default=2)
    run_p.add_argument("--max-attempts", type=int, default=3)
    run_p.add_argument("--pass-score-threshold", type=float, default=8.5)
    run_p.add_argument("--session-budget-cap-usd", type=float, default=1.25)
    run_p.add_argument("--strict-neural", default="true")
    run_p.add_argument("--rights-confirmed", default="false")
    run_p.add_argument("--private-unreleased", default="false")
    run_p.add_argument("--club-humanize-stems", default="true")
    run_p.add_argument("--dj-extended-mix", default="true")
    run_p.add_argument("--director-state-path", default=str(DEFAULT_DIRECTOR_STATE_PATH))
    run_p.add_argument("--digest-path", default=str(DEFAULT_AUTOPILOT_DIGEST_PATH))
    run_p.add_argument("--taste-memory-path", default=str(DEFAULT_TASTE_MEMORY_JSON_PATH))
    run_p.add_argument("--summary-path", default="SUMMARY.md")
    run_p.add_argument("--latest-status-path", default=str(DEFAULT_LATEST_STATUS_PATH))
    run_p.add_argument("--run-history-path", default=str(DEFAULT_RUN_HISTORY_PATH))

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "catalog":
        cat = load_artist_dna_catalog()
        print(
            json.dumps(
                {
                    "catalog_version": cat.catalog_version,
                    "artists": [a.to_dict() for a in cat.artists],
                    "originality_twists": [
                        {"id": t.id, "label": t.label, "directive": t.directive}
                        for t in cat.originality_twists
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "plan":
        valid_vocal_styles = (
            "build_hook_only",
            "micro_chops",
            "deadpan_mantra",
            "instrumental_dub",
            "short_vocal_hook",
            "chopped_ukg",
            "soulful_hook",
            "minimal_spoken",
        )
        vocal_opt: VocalStyle | None = (
            args.vocal_style if args.vocal_style in valid_vocal_styles else None
        )
        brief = plan_director_brief(
            target_genre=args.genre,
            mode=args.mode,
            source_filename=args.filename,
            requested_artists=_parse_csv(args.artists),
            favorite_artists=_parse_csv(args.favorites),
            custom_vibe_note=args.vibe,
            vocal_style=vocal_opt,
            vocal_mode=args.vocal_mode,
            melodic_density=args.melodic_density,
            preferred_engine=args.engine,
            quality_mode=args.quality_mode,
            use_gemini=not args.no_gemini,
        )
        print(json.dumps(brief.to_dict(), indent=2))
        return 0

    raw_genres = _parse_csv(args.genres) or ("uk_garage", "tech_house")
    typed_genres: tuple[TargetGenre, ...] = tuple(_normalize_genre(g) for g in raw_genres)
    cfg = DirectorRunConfig(
        mode=args.mode,
        genres=typed_genres,
        favorite_artists=_parse_csv(args.favorites),
        requested_artists=_parse_csv(args.artists),
        source_filename=str(args.filename or "").strip(),
        custom_vibe_note=str(args.vibe or "").strip(),
        vocal_mode=str(args.vocal_mode or "auto").strip().lower(),
        melodic_density=str(args.melodic_density or "auto").strip().lower(),
        preferred_engine=str(args.engine or "auto").strip(),
        quality_mode=str(args.quality_mode or "studio").strip().lower(),
        target_tracks=int(args.target_tracks),
        max_attempts=int(args.max_attempts),
        pass_score_threshold=float(args.pass_score_threshold),
        session_budget_cap_usd=float(args.session_budget_cap_usd),
        strict_neural=_parse_bool(args.strict_neural),
        rights_attestation_confirmed=_parse_bool(args.rights_confirmed),
        is_private_unreleased=_parse_bool(args.private_unreleased),
        club_humanize_stems=_parse_bool(args.club_humanize_stems),
        dj_extended_mix=_parse_bool(args.dj_extended_mix),
        director_state_path=Path(args.director_state_path),
        digest_path=Path(args.digest_path),
        taste_memory_path=Path(args.taste_memory_path),
        summary_path=Path(args.summary_path),
        latest_status_path=Path(args.latest_status_path),
        run_history_path=Path(args.run_history_path),
    )
    res = run_director_session(cfg)
    print(
        json.dumps(
            {
                "director_session_id": res.director_session_id,
                "status": res.status,
                "halt_reason": res.halt_reason,
                "shortlist_winners": len(res.shortlist_winners),
                "total_session_spend_usd": res.total_session_spend_usd,
            },
            indent=2,
        )
    )
    return 0 if res.status in ("completed", "partial", "halted_budget", "halted_modal_cap") else 1


if __name__ == "__main__":
    sys.exit(main())
