"""Hit-Track Structural DNA, Minimal Vocal Economy & Melodic-Density Engine (Wave 13).

Solves the two core producer gaps identified by direct human ear-testing:
1. AI-sounding / verbose lyrics -> replaces full verses and generic dance-pop cliches
   with authentic club vocal economy (`build_hook_only` default: ONE 2-5 word
   conversational hook landed on the Build before a 1-bar fakeout, leaving Drop 1 &
   Drop 2 90% pure drums + bass; plus `micro_chops`, `deadpan_mantra`,
   `instrumental_dub`, and selective `short_vocal_hook`).
2. Always-melodic tracks -> introduces first-class `melodic_density` control
   (`percussive_raw`, `bass_hook_stabs`, `melodic_soul`) with automatic rotation
   grounded in 20M-300M stream club hits so raw minimal/percussive weapons stay
   free of lush Rhodes ballads and busy chord progressions unless explicitly desired.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]

from packages.orchestrator.taste_memory import _resolve_config_path

VocalMode = Literal[
    "build_hook_only",
    "micro_chops",
    "deadpan_mantra",
    "instrumental_dub",
    "short_vocal_hook",
]
VocalModeInput = Literal[
    "auto",
    "build_hook_only",
    "micro_chops",
    "deadpan_mantra",
    "instrumental_dub",
    "short_vocal_hook",
]
MelodicDensity = Literal["percussive_raw", "bass_hook_stabs", "melodic_soul"]
MelodicDensityInput = Literal["auto", "percussive_raw", "bass_hook_stabs", "melodic_soul"]

VALID_VOCAL_MODES: tuple[VocalMode, ...] = (
    "build_hook_only",
    "micro_chops",
    "deadpan_mantra",
    "instrumental_dub",
    "short_vocal_hook",
)
VALID_MELODIC_DENSITIES: tuple[MelodicDensity, ...] = (
    "percussive_raw",
    "bass_hook_stabs",
    "melodic_soul",
)

DEFAULT_HIT_DNA_PATH = _resolve_config_path("hit_structure_dna.yaml")

# Expanded hard regexes catching AI dance-pop cliches and sung arrangement stage directions.
AI_LYRIC_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:"
        r"city\s+lights?|neon|midnight|electric|starlight|velvet|skyline|heartbeat|"
        r"shadows?|stories\s+left\s+untold|silver\s+haze|fading\s+light|"
        r"echo\s+in\s+the\s+dark|cross\s+that\s+line|lose\s+control|"
        r"hold\s+me\s+close|room\s+goes\s+dark|never\s+stop\s+the\s+motion|"
        r"feel\s+the\s+(?:heat|vibe|rush|magic)|hands\s+up\s+high|"
        r"dance\s+all\s+night|bassline\s+drops?|"
        r"locked\s+in\s+together|own\s+the\s+floor|shake\s+the\s+floor|"
        r"chasing\s+(?:the\s+night|the\s+light)|"
        r"rhythm\s+(?:takes|in\s+my\s+veins|never\s+dies)|"
        r"lost\s+in\s+the\s+(?:music|sound|groove|night)"
        r")\b",
        re.IGNORECASE,
    ),
)

STAGE_DIRECTION_LEAK_RE = re.compile(
    r"\b(?:"
    r"minimal\s+rolling\s+groove|tightening\s+snare|snare\s+roll|snare\s+build|"
    r"filtered\s+(?:rhodes|chords|bass|stabs|synth|pad|groove)|"
    r"two[\s-]?step|2[\s-]?step|wobble|sub[\s-]?bass|bass\s*line|bassline|"
    r"uk\s*garage|ukg|speed\s*garage|tech\s*house|bpm|reese|808|909|dj|"
    r"reload|wheel\s*up|spin\s+it\s+back|lufs|dbtp|camelot|kick\s*drum|"
    r"hi[\s-]?hat|drop\s+the\s+bass|feel\s+the\s+bass|step\s+to\s+the\s+bass|"
    r"heavy\s+sub|dubplate|synthesizer|sidechain|compressor|frequency|hertz|\d+\s*hz|"
    r"rising\s+tension|club\s+pocket|rimshot|minor[\s-]?9th|minor[\s-]?7th|"
    r"rhodes\s+chords?|organ\s+stabs?|breakdown|drop\s+[12]|16[\s-]?bar|8[\s-]?bar|"
    r"outro|intro|percussion\s+pocket|vocal\s+chop\s+tease|white[\s-]?label"
    r")\b",
    re.IGNORECASE,
)

# Melodic/chord phrases stripped from captions when `percussive_raw` is active
_RAW_STRIP_MELODIC_RE = re.compile(
    r"(?:,\s*)?\b(?:"
    r"(?:moody|warm|lush|sunset|dreamy|silky|euphoric|deep[\s-]?house|dark|neo[\s-]?soul|"
    r"classic\s+90s|filtered|spacey|tape[\s-]?delayed)?\s*"
    r"(?:fender\s+)?(?:rhodes|juno|prophet|piano|string|harp|pad|organ)?\s*"
    r"(?:minor[\s-]?(?:7th|9th|11th)|major[\s-]?7th)?\s*"
    r"(?:rhodes\s+chords?|piano\s+chords?|juno\s+pads?|synth\s+pads?|chord\s+progressions?|"
    r"chords?\s+bloom|chords?|pads?|arpeggios?|counter[\s-]?melodies|string\s+swells?|"
    r"guitar/harp\s+plucks?|melodic\s+lead)"
    r")\b",
    re.IGNORECASE,
)

_PERCUSSIVE_RAW_PROMPT_CUES_RE = re.compile(
    r"\b(?:percussive|raw\s+groove|minimal\s+groove|non[\s-]?melodic|not\s+melodic|"
    r"no\s+chords?|zero\s+chords?|drum[\s-]?led|drums?\s+and\s+bass\s+only|"
    r"stripped[\s-]?back|hypnotic\s+roller|dark\s+roller|tool|weapon|groove[\s-]?first)\b",
    re.IGNORECASE,
)
_MELODIC_SOUL_PROMPT_CUES_RE = re.compile(
    r"\b(?:melodic|lush\s+chords?|euphoric|sunset|emotional|soulful\s+rhodes|"
    r"warm\s+pads?|dreamy|piano\s+chords?|uplifting)\b",
    re.IGNORECASE,
)
_BASS_STABS_PROMPT_CUES_RE = re.compile(
    r"\b(?:stabs?|organ\s+bass|dub\s+chords?|bouncy\s+bass|wobble\s+hook|fm\s+bass)\b",
    re.IGNORECASE,
)

_BUILD_HOOK_PROMPT_CUES_RE = re.compile(
    r"\b(?:build\s+hook|hook\s+on\s+(?:the\s+)?build|minimal\s+words?|minimal\s+vocal|"
    r"pre[\s-]?drop\s+hook|one[\s-]?line\s+hook|just\s+a\s+hook)\b",
    re.IGNORECASE,
)
_MICRO_CHOPS_PROMPT_CUES_RE = re.compile(
    r"\b(?:vocal\s+chops?|micro[\s-]?chops?|chopped\s+vocal|pitched\s+chops?|vocal\s+cuts?|"
    r"vocal\s+slices?|syllable\s+chops?)\b",
    re.IGNORECASE,
)
_DEADPAN_PROMPT_CUES_RE = re.compile(
    r"\b(?:deadpan|spoken\s+word|spoken\s+vocal|spoken\s+hook|spoken\s+refrain|"
    r"minimal\s+spoken|chanted\s+hook|mantra)\b",
    re.IGNORECASE,
)
_INSTRUMENTAL_PROMPT_CUES_RE = re.compile(
    r"\b(?:instrumental(?:\s+only)?|no\s+vocals?|without\s+vocals?|dub\s+mix|"
    r"purely\s+instrumental|beats?\s+only|zero\s+lead\s+vocals?|no\s+lead\s+vocals?|"
    r"strictly\s+instrumental|club\s+dubplate)\b",
    re.IGNORECASE,
)
_SHORT_VOCAL_PROMPT_CUES_RE = re.compile(
    r"\b(?:soulful\s+hook|soulful\s+vocal|r&b\s+hook|female\s+vocal\s+hook|"
    r"vocal\s+refrain|sung\s+hook|diva\s+hook)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MelodicDensitySpec:
    id: MelodicDensity
    label: str
    caption_directive: str
    negative_additions: str
    strip_melodic_terms: bool


@dataclass(frozen=True)
class VocalModeSpec:
    id: VocalMode
    label: str
    max_sung_lines: int
    max_words_per_line: int
    is_instrumental: bool
    caption_directive: str
    vocal_block_directive: str
    negative_additions: str


@lru_cache(maxsize=4)
def load_hit_structure_dna(path: Path | None = None) -> dict[str, Any]:
    """Load `config/hit_structure_dna.yaml` with safe defaults."""
    resolved = path if path is not None else DEFAULT_HIT_DNA_PATH
    if not resolved.is_file():
        return {}
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _stable_pick(seed_text: str, length: int) -> int:
    if length <= 0:
        return 0
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % length


def normalize_vocal_mode(raw: str | None) -> VocalMode | None:
    """Normalize explicit vocal mode aliases into canonical `VocalMode` (or `None` for auto)."""
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not val or val == "auto":
        return None
    aliases: dict[str, VocalMode] = {
        "build_hook_only": "build_hook_only",
        "build_hook": "build_hook_only",
        "hook_on_build": "build_hook_only",
        "minimal_hook": "build_hook_only",
        "micro_chops": "micro_chops",
        "chopped_ukg": "micro_chops",
        "vocal_chops": "micro_chops",
        "deadpan_mantra": "deadpan_mantra",
        "minimal_spoken": "deadpan_mantra",
        "spoken_hook": "deadpan_mantra",
        "instrumental_dub": "instrumental_dub",
        "instrumental": "instrumental_dub",
        "dub": "instrumental_dub",
        "short_vocal_hook": "short_vocal_hook",
        "soulful_hook": "short_vocal_hook",
    }
    return aliases.get(val)


def normalize_melodic_density(raw: str | None) -> MelodicDensity | None:
    """Normalize explicit melodic density aliases into canonical `MelodicDensity`."""
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not val or val == "auto":
        return None
    aliases: dict[str, MelodicDensity] = {
        "percussive_raw": "percussive_raw",
        "raw": "percussive_raw",
        "minimal": "percussive_raw",
        "percussive": "percussive_raw",
        "no_chords": "percussive_raw",
        "bass_hook_stabs": "bass_hook_stabs",
        "balanced": "bass_hook_stabs",
        "stabs": "bass_hook_stabs",
        "groove_stabs": "bass_hook_stabs",
        "melodic_soul": "melodic_soul",
        "melodic": "melodic_soul",
        "euphoric": "melodic_soul",
        "chords": "melodic_soul",
    }
    return aliases.get(val)


def get_melodic_density_spec(density: MelodicDensity) -> MelodicDensitySpec:
    data = load_hit_structure_dna()
    raw_map = data.get("melodic_densities") or {}
    entry = raw_map.get(density) if isinstance(raw_map, Mapping) else None
    if isinstance(entry, Mapping):
        return MelodicDensitySpec(
            id=density,
            label=str(entry.get("label") or density),
            caption_directive=str(entry.get("caption_directive") or "").strip(),
            negative_additions=str(entry.get("negative_additions") or "").strip(),
            strip_melodic_terms=bool(entry.get("strip_melodic_terms", density == "percussive_raw")),
        )
    if density == "percussive_raw":
        return MelodicDensitySpec(
            id="percussive_raw",
            label="Raw Percussive (Zero Chords)",
            caption_directive=(
                "stripped-back raw percussive groove, drums and mono sub-bass carrying 90% of "
                "the track, dry minimal rhythmic hits, zero chord progressions, no lush pads"
            ),
            negative_additions=(
                "lush chord progressions, rhodes piano ballad, melodic synth lead, dreamy pads, "
                "emotional pop chords, dense harmonies"
            ),
            strip_melodic_terms=True,
        )
    if density == "melodic_soul":
        return MelodicDensitySpec(
            id="melodic_soul",
            label="Melodic Soul & Warm Chords",
            caption_directive=(
                "warm late-night minor-9th Rhodes and analog Juno chords balanced with tight "
                "swung club drums and deep mono sub-bass"
            ),
            negative_additions="cheesy edm big room melody, saccharine pop ballad",
            strip_melodic_terms=False,
        )
    return MelodicDensitySpec(
        id="bass_hook_stabs",
        label="Bass-Led & Dry Stabs",
        caption_directive=(
            "bassline-driven club groove punctuated by short dry staccato off-beat organ or "
            "dub stabs, 1-to-2 chord hypnotic loop without busy pop chord progressions"
        ),
        negative_additions=(
            "melodic pop ballad, lush orchestral strings, long sustained trance pads"
        ),
        strip_melodic_terms=False,
    )


def get_vocal_mode_spec(mode: VocalMode) -> VocalModeSpec:
    data = load_hit_structure_dna()
    raw_map = data.get("vocal_modes") or {}
    entry = raw_map.get(mode) if isinstance(raw_map, Mapping) else None
    if isinstance(entry, Mapping):
        return VocalModeSpec(
            id=mode,
            label=str(entry.get("label") or mode),
            max_sung_lines=int(entry.get("max_sung_lines", 3)),
            max_words_per_line=int(entry.get("max_words_per_line", 6)),
            is_instrumental=bool(entry.get("is_instrumental", mode == "instrumental_dub")),
            caption_directive=str(entry.get("caption_directive") or "").strip(),
            vocal_block_directive=str(entry.get("vocal_block_directive") or "").strip(),
            negative_additions=str(entry.get("negative_additions") or "").strip(),
        )
    if mode == "instrumental_dub":
        return VocalModeSpec(
            id="instrumental_dub",
            label="Pure Instrumental Dubplate",
            max_sung_lines=0,
            max_words_per_line=0,
            is_instrumental=True,
            caption_directive=(
                "100% purely instrumental underground club dubplate with zero vocals"
            ),
            vocal_block_directive="Strictly instrumental club dubplate — zero vocals.",
            negative_additions="vocals, singing, lyrics, voice, rapper, choir, spoken word",
        )
    if mode == "micro_chops":
        return VocalModeSpec(
            id="micro_chops",
            label="Rhythmic Micro-Chops",
            max_sung_lines=3,
            max_words_per_line=4,
            is_instrumental=False,
            caption_directive=(
                "strictly rhythmic pitched vocal syllable chops treated like percussion hits, "
                "zero sung verses"
            ),
            vocal_block_directive=(
                "Percussive pitched vocal micro-chops (1-to-3 word cuts) locked to off-beat 16ths."
            ),
            negative_additions="full lyrics, narrative verses, pop chorus singing, ballad vocals",
        )
    if mode == "deadpan_mantra":
        return VocalModeSpec(
            id="deadpan_mantra",
            label="Deadpan Club Mantra",
            max_sung_lines=3,
            max_words_per_line=5,
            is_instrumental=False,
            caption_directive=(
                "bone-dry deadpan spoken club vocal mantra repeating one 2-to-5 word hook on builds"
            ),
            vocal_block_directive=(
                "Bone-dry deadpan spoken club one-liner on builds and turnarounds; zero singing."
            ),
            negative_additions="melodic singing, pop ballad vocals, auto-tune pop chorus",
        )
    if mode == "short_vocal_hook":
        return VocalModeSpec(
            id="short_vocal_hook",
            label="Short Soulful Club Hook",
            max_sung_lines=5,
            max_words_per_line=7,
            is_instrumental=False,
            caption_directive=(
                "sparse soulful sampled vocal refrain on builds and breakdown "
                "with instrumental drops"
            ),
            vocal_block_directive=(
                "Sparse vintage-sampled soulful hook refrain on builds and breakdown."
            ),
            negative_additions="full pop verses, verbose storytelling lyrics, cheesy pop chorus",
        )
    return VocalModeSpec(
        id="build_hook_only",
        label="Build Hook Only (Hit Default)",
        max_sung_lines=3,
        max_words_per_line=6,
        is_instrumental=False,
        caption_directive=(
            "mostly instrumental club groove with ONLY a single 2-to-5 word dry vocal hook on "
            "the pre-drop build before a 1-bar cutout, leaving drops pure drums and bass"
        ),
        vocal_block_directive=(
            "Minimal build-only vocal hook: ONE 2-to-5 word dry conversational sample phrase "
            "on the build before a 1-bar fakeout; drops remain 90% instrumental."
        ),
        negative_additions=(
            "full sung verses, pop song vocals, wordy lyrics, r&b ballad singing, "
            "continuous singing throughout drop"
        ),
    )


def resolve_melodic_density(
    *,
    explicit_density: str | None = None,
    creative_prompt: str = "",
    target_genre: str = "uk_garage",
    artist_default: str | None = None,
    recent_densities: tuple[str, ...] = (),
    seed_salt: str = "",
) -> MelodicDensity:
    """Resolve `percussive_raw` / `bass_hook_stabs` / `melodic_soul` intelligently.

    Priority:
    1. Explicit user/director selection (never overridden)
    2. Explicit cues in `creative_prompt`
    3. Artist DNA default (unless the last 2 consecutive tracks already used `melodic_soul`)
    4. Genre hit-rotation table (ensuring raw percussive & bass-led tracks dominate)
    """
    explicit = normalize_melodic_density(explicit_density)
    if explicit is not None:
        return explicit

    prompt = creative_prompt or ""
    if _PERCUSSIVE_RAW_PROMPT_CUES_RE.search(prompt):
        return "percussive_raw"
    if _MELODIC_SOUL_PROMPT_CUES_RE.search(prompt):
        return "melodic_soul"
    if _BASS_STABS_PROMPT_CUES_RE.search(prompt):
        return "bass_hook_stabs"

    # Prevent consecutive melodic_soul drift when auto-rotating
    recent_list = [d for d in recent_densities if d in VALID_MELODIC_DENSITIES]
    art_norm = normalize_melodic_density(artist_default)
    if art_norm is not None:
        if art_norm == "melodic_soul" and recent_list and recent_list[0] == "melodic_soul":
            return "percussive_raw"
        return art_norm

    data = load_hit_structure_dna()
    rot_map = data.get("genre_density_rotation") or {}
    genre_key = (target_genre or "uk_garage").strip().lower()
    raw_rot = rot_map.get(genre_key) if isinstance(rot_map, Mapping) else None
    rotation: list[MelodicDensity] = [
        d
        for item in (raw_rot or ["percussive_raw", "bass_hook_stabs", "percussive_raw"])
        if (d := normalize_melodic_density(str(item))) is not None
    ]
    if not rotation:
        rotation = ["percussive_raw", "bass_hook_stabs"]

    idx = _stable_pick(f"{genre_key}::density::{seed_salt}::{len(recent_list)}", len(rotation))
    chosen = rotation[idx]
    if chosen == "melodic_soul" and recent_list and recent_list[0] == "melodic_soul":
        return "percussive_raw"
    return chosen


def resolve_vocal_mode(
    *,
    explicit_mode: str | None = None,
    creative_prompt: str = "",
    explicit_lyrics: str = "",
    target_genre: str = "uk_garage",
    artist_default: str | None = None,
    seed_salt: str = "",
) -> VocalMode:
    """Resolve minimal hit-record vocal mode (`build_hook_only` default, never verbose pop)."""
    if explicit_lyrics.strip():
        if explicit_lyrics.strip().lower() in ("[instrumental]", "instrumental"):
            return "instrumental_dub"
        explicit = normalize_vocal_mode(explicit_mode)
        return explicit if explicit is not None else "short_vocal_hook"

    explicit = normalize_vocal_mode(explicit_mode)
    if explicit is not None:
        return explicit

    prompt = creative_prompt or ""
    if _INSTRUMENTAL_PROMPT_CUES_RE.search(prompt):
        return "instrumental_dub"
    if _BUILD_HOOK_PROMPT_CUES_RE.search(prompt):
        return "build_hook_only"
    if _DEADPAN_PROMPT_CUES_RE.search(prompt):
        return "deadpan_mantra"
    if _MICRO_CHOPS_PROMPT_CUES_RE.search(prompt):
        return "micro_chops"
    if _SHORT_VOCAL_PROMPT_CUES_RE.search(prompt):
        return "short_vocal_hook"
    if re.search(
        r"\b(?:vocal|vocals|singing|singer|sung|chorus|acapella|mc|rap)\b", prompt, re.IGNORECASE
    ):
        return "build_hook_only"

    art_norm = normalize_vocal_mode(artist_default)
    if art_norm is not None:
        return art_norm

    data = load_hit_structure_dna()
    rot_map = data.get("genre_vocal_rotation") or {}
    genre_key = (target_genre or "uk_garage").strip().lower()
    raw_rot = rot_map.get(genre_key) if isinstance(rot_map, Mapping) else None
    rotation: list[VocalMode] = [
        m
        for item in (raw_rot or ["build_hook_only", "micro_chops"])
        if (m := normalize_vocal_mode(str(item))) is not None
    ]
    if not rotation:
        return "build_hook_only"
    if not seed_salt:
        return rotation[0]
    return rotation[_stable_pick(f"{genre_key}::vocal::{seed_salt}", len(rotation))]


def pick_conversational_micro_hook(
    *,
    genre_key: str,
    vocal_mode: VocalMode,
    seed_salt: str = "",
) -> tuple[str, str]:
    """Return `(primary_build_hook, optional_chop_echo)` using natural human club phrasing."""
    if vocal_mode == "instrumental_dub":
        return "", ""
    data = load_hit_structure_dna()
    hooks_root = data.get("conversational_micro_hooks") or {}
    g_map = hooks_root.get(genre_key) or hooks_root.get("uk_garage") or {}
    primary_pool = (
        list(g_map.get(vocal_mode) or g_map.get("build_hook_only") or [])
        if isinstance(g_map, Mapping)
        else []
    )
    chop_pool = (
        list(g_map.get("micro_chops") or ["(Wait — wait)", "(Right there)"])
        if isinstance(g_map, Mapping)
        else ["(Wait — wait)", "(Right there)"]
    )
    if not primary_pool:
        primary_pool = ["Wait a minute", "Say it again", "Don't tell me", "Too late now"]

    primary = str(
        primary_pool[_stable_pick(f"{genre_key}:{vocal_mode}:{seed_salt}:p", len(primary_pool))]
    )
    chop = str(chop_pool[_stable_pick(f"{genre_key}:{vocal_mode}:{seed_salt}:c", len(chop_pool))])
    return primary, chop


def strip_melodic_chords_from_caption(text: str) -> str:
    """Strip chord-progression / lush Rhodes / pad language when `percussive_raw` is active."""
    if not text or not text.strip():
        return ""
    cleaned = _RAW_STRIP_MELODIC_RE.sub(" ", text)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s*\.\s*\.+", ". ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;.")
    return cleaned


def contains_ai_lyric_cliche_or_stage_leak(line: str) -> bool:
    """Return True if a non-bracket lyric line contains AI cliches or sung stage directions."""
    text = (line or "").strip()
    if not text or text.startswith("["):
        return False
    if STAGE_DIRECTION_LEAK_RE.search(text):
        return True
    return any(pat.search(text) for pat in AI_LYRIC_CLICHE_PATTERNS)


def build_hit_lyrics_template(
    *,
    genre_key: str,
    vocal_mode: VocalMode,
    melodic_density: MelodicDensity,
    seed_salt: str = "",
) -> str:
    """Construct authentic, minimal hit-record lyrics & section tags (zero AI verses)."""
    primary, chop = pick_conversational_micro_hook(
        genre_key=genre_key,
        vocal_mode=vocal_mode,
        seed_salt=seed_salt,
    )

    if melodic_density == "percussive_raw":
        intro_tag = "[Intro]"
        breakdown_tag = "[Breakdown]"
        drop1_tag = "[Drop 1 - Groove]"
        drop2_tag = "[Drop 2 - Switch]"
    elif melodic_density == "melodic_soul":
        intro_tag = "[Intro]"
        breakdown_tag = "[Breakdown]"
        drop1_tag = "[Drop 1 - Chords]"
        drop2_tag = "[Drop 2 - Lift]"
    else:
        intro_tag = "[Intro]"
        breakdown_tag = "[Breakdown]"
        drop1_tag = "[Drop 1 - Bounce]"
        drop2_tag = "[Drop 2 - Switch]"

    outro_tag = "[Outro]"

    if vocal_mode == "instrumental_dub":
        return (
            f"{intro_tag}\n\n"
            "[Build]\n\n"
            f"{drop1_tag}\n\n"
            f"{breakdown_tag}\n\n"
            f"{drop2_tag}\n\n"
            f"{outro_tag}"
        )

    if vocal_mode == "build_hook_only":
        # Hit structure: ONE memorable conversational hook on Build + 1-bar fakeout;
        # Drop 1 is 100% pure groove; Build 2 / Breakdown repeats the hook once before Drop 2.
        return (
            f"{intro_tag}\n\n"
            "[Build]\n"
            f"{primary}\n\n"
            f"{drop1_tag}\n\n"
            f"{breakdown_tag}\n"
            f"{primary}\n\n"
            f"{drop2_tag}\n"
            f"{chop}\n\n"
            f"{outro_tag}"
        )

    if vocal_mode == "micro_chops":
        return (
            f"{intro_tag}\n\n"
            "[Build]\n"
            f"{chop}\n\n"
            f"{drop1_tag}\n\n"
            f"{breakdown_tag}\n"
            f"{chop}\n\n"
            f"{drop2_tag}\n"
            f"{chop}\n\n"
            f"{outro_tag}"
        )

    if vocal_mode == "deadpan_mantra":
        return (
            f"{intro_tag}\n\n"
            "[Build]\n"
            f"{primary}\n\n"
            f"{drop1_tag}\n\n"
            f"{breakdown_tag}\n"
            f"{primary}\n\n"
            f"{drop2_tag}\n"
            f"{primary}\n\n"
            f"{outro_tag}"
        )

    # `short_vocal_hook` — selective soulful hook on builds/breakdown, still spacious drops
    return (
        f"{intro_tag}\n\n"
        "[Build]\n"
        f"{primary}\n\n"
        f"{drop1_tag}\n"
        f"{chop}\n\n"
        f"{breakdown_tag}\n"
        f"{primary}\n\n"
        f"{drop2_tag}\n"
        f"{chop}\n\n"
        f"{outro_tag}"
    )


def enforce_vocal_mode_sparsity(
    lyrics_with_tags: str,
    *,
    genre_key: str,
    vocal_mode: VocalMode,
    seed_salt: str = "",
) -> str:
    """Enforce strict human club vocal sparsity, strip stage-direction leaks & AI cliches."""
    if not lyrics_with_tags or not lyrics_with_tags.strip():
        return lyrics_with_tags

    spec = get_vocal_mode_spec(vocal_mode)
    primary, chop = pick_conversational_micro_hook(
        genre_key=genre_key,
        vocal_mode=vocal_mode,
        seed_salt=seed_salt,
    )

    lines = lyrics_with_tags.splitlines()
    has_build_or_break = any(
        ln.strip().lower().startswith(("[build", "[breakdown", "[bridge", "[pre-chorus"))
        for ln in lines
    )
    out_lines: list[str] = []
    current_tag_low = ""
    total_sung = 0
    section_sung = 0

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if stripped.startswith("["):
            current_tag_low = stripped.lower()
            section_sung = 0
            out_lines.append(stripped)
            continue

        # Instrumental dub: zero sung lines allowed anywhere
        if spec.is_instrumental or spec.max_sung_lines <= 0:
            continue

        # Intro & Outro are ALWAYS 100% instrumental for DJ mixing
        if current_tag_low.startswith("[intro") or current_tag_low.startswith("[outro"):
            continue

        # Build-hook-only keeps Drop 1 instrumental whenever a Build/Breakdown carries the hook
        if (
            vocal_mode == "build_hook_only"
            and has_build_or_break
            and current_tag_low.startswith("[drop 1")
        ):
            continue

        if total_sung >= spec.max_sung_lines:
            continue

        max_in_section = (
            1 if vocal_mode in ("build_hook_only", "micro_chops", "deadpan_mantra") else 2
        )
        if section_sung >= max_in_section:
            continue

        # Replace any AI cliche, stage-direction leak, or over-syllabic line with crisp club hook
        candidate = stripped
        syllable_cap = (
            5
            if vocal_mode == "micro_chops"
            else (8 if vocal_mode in ("build_hook_only", "deadpan_mantra") else 14)
        )
        est_syllables = len(re.findall(r"[aeiouy]+", candidate.lower()))
        if contains_ai_lyric_cliche_or_stage_leak(candidate):
            candidate = chop if (candidate.startswith("(") and candidate.endswith(")")) else primary
        else:
            words = candidate.split()
            if (
                spec.max_words_per_line > 0 and len(words) > spec.max_words_per_line + 2
            ) or est_syllables > syllable_cap:
                candidate = (
                    chop if (candidate.startswith("(") and candidate.endswith(")")) else primary
                )

        if candidate:
            out_lines.append(candidate)
            total_sung += 1
            section_sung += 1

    return "\n".join(out_lines).strip()


def simplify_bracket_tags_for_acestep(lyrics_with_tags: str) -> str:
    """Convert `[Build - Minimal rolling groove, tightening snare]` -> `[Build]` for ACE-Step 1.5.

    ACE-Music V1 Flash treats dash-separated bracket descriptions as silent arrangement
    directives, whereas ACE-Step 1.5 / Jukebox 1.2 occasionally vocalize long prose inside
    square brackets. Stripping the descriptive tail for ACE-Step prevents sung stage directions,
    and injecting `[Instrumental]` under empty `[Drop 1]`/`[Drop 2]` sections prevents ACE-Step
    from hallucinating unwanted pop vocals over instrumental club drops.
    """
    if not lyrics_with_tags or not lyrics_with_tags.strip():
        return lyrics_with_tags
    if lyrics_with_tags.strip().lower() == "[instrumental]":
        return "[Instrumental]"

    canonical_map = {
        "intro": "[Intro]",
        "verse": "[Verse]",
        "verse 1": "[Verse 1]",
        "verse 2": "[Verse 2]",
        "pre-chorus": "[Pre-Chorus]",
        "build": "[Build]",
        "buildup": "[Build]",
        "build-up": "[Build]",
        "chorus": "[Chorus]",
        "drop": "[Drop]",
        "drop 1": "[Drop 1]",
        "drop 2": "[Drop 2]",
        "groove": "[Instrumental]",
        "groove a": "[Instrumental]",
        "breakdown": "[Bridge]",
        "bridge": "[Bridge]",
        "outro": "[Outro]",
        "instrumental": "[Instrumental]",
    }

    out: list[str] = []
    for raw_line in lyrics_with_tags.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if out and out[-1] != "":
                out.append("")
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            inner = stripped[1:-1].strip()
            head = re.split(r"\s*[-—:]\s*", inner, maxsplit=1)[0].strip().lower()
            mapped = canonical_map.get(head)
            if mapped is not None:
                out.append(mapped)
            else:
                # Keep short 1-2 word tag safely
                short_head = " ".join(head.split()[:2]).title() or "Instrumental"
                out.append(f"[{short_head}]")
        else:
            # Final defense: drop any stray non-bracket stage direction line
            if not STAGE_DIRECTION_LEAK_RE.search(stripped):
                out.append(stripped)

    # Wave 42: Ensure empty [Drop], [Drop 1], [Drop 2] sections explicitly carry [Instrumental]
    anchored: list[str] = []
    for idx, line in enumerate(out):
        anchored.append(line)
        if line in ("[Drop]", "[Drop 1]", "[Drop 2]"):
            # Look ahead to next non-empty line
            next_non_empty = ""
            for j in range(idx + 1, len(out)):
                if out[j].strip():
                    next_non_empty = out[j].strip()
                    break
            if (
                not next_non_empty or next_non_empty.startswith("[")
            ) and next_non_empty != "[Instrumental]":
                anchored.append("[Instrumental]")
    return "\n".join(anchored).strip()


def filter_cross_genre_taste_traits(
    traits: tuple[str, ...] | list[str],
    *,
    target_genre: str,
    melodic_density: MelodicDensity,
) -> tuple[str, ...]:
    """Prevent cross-genre & melodic bleed from global `positive_traits` into target briefs."""
    genre_key = (target_genre or "uk_garage").strip().lower()
    foreign_tokens: dict[str, tuple[str, ...]] = {
        "tech_house": (
            "uk garage",
            "ukg",
            "2-step",
            "2 step",
            "two-step",
            "speed garage",
            "bassline",
            "reese",
        ),
        "uk_garage": (
            "tech house",
            "sheffield bassline",
            "2-step",
            "2 step",
            "two-step",
            "reese",
            "wobble",
            "dubstep",
        ),
        "speed_garage": (
            "tech house",
            "2-step",
            "2 step",
            "two-step",
            "reese",
            "wobble",
            "dubstep",
        ),
        "bassline": ("tech house", "2-step", "2 step", "two-step", "dubstep"),
    }
    banned_genre = foreign_tokens.get(genre_key, ())
    banned_melodic = (
        ("chord", "rhodes", "melodic", "pad", "piano", "euphoric")
        if melodic_density == "percussive_raw"
        else ()
    )

    kept: list[str] = []
    for raw in traits:
        clean = " ".join(str(raw or "").split()).strip()
        if not clean:
            continue
        low = clean.lower()
        if any(tok in low for tok in banned_genre):
            continue
        if any(tok in low for tok in banned_melodic):
            continue
        if clean not in kept:
            kept.append(clean)
    return tuple(kept)
