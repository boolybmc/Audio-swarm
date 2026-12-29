"""Gemini Songwriter & Producer Prompt Translator for Frontier Music Engines.

Translates short producer vibe descriptions into model-native musical blueprints for
`ACE-Music V1 Flash` (`--lyrics-file` + `--plan`), `Google Lyria 4` / `Lyria 3.5`,
`ACE-Step 1.5 XL-SFT`, and `LAION Humaneness-Jukebox 1.2`:

- Pure musical descriptions (`<= 420` chars) with ZERO DSP spec-sheet jargon
  (no `LUFS`, `Camelot`, `<120 Hz`, `16-bar club drop preview`).
- Automatic artist-name scrubbing into concrete sonic physics (drums, bass timbre,
  chord voicings, vocal chop style) so zero copyrighted artist names leak to synthesis.
- Structured section tags with arrangement notes (`[Intro - ...]`, `[Verse 1 - ...]`,
  `[Build - ...]`, `[Drop 1 - ...]`, `[Breakdown - ...]`, `[Drop 2 - ...]`, `[Outro - ...]`)
  plus real singable UKG/House vocal hook phrases whenever vocals/hooks are requested.
- Genre-specific anti-cheese negative prompts preventing retro 80s brass/sax/disco bleed.
- Uses free-tier `gemini-helium` (fallback `gemini-3.5-flash-lite`) when `GEMINI_API_KEY`
  is available and `is_private_unreleased=False`, with a rich deterministic offline fallback.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from packages.orchestrator.taste_learner import LearnedProducerProfile

DEFAULT_SONGWRITER_MODELS: tuple[str, ...] = (
    "gemini-helium",
    "gemini-3.5-flash-lite",
)
MAX_PRODUCER_CAPTION_CHARS = 420

GENRE_ANTI_CHEESE_NEGATIVES: dict[str, str] = {
    "uk_garage": (
        "brass horns, saxophone, trumpet, horn section, 80s disco, cheesy funk guitar, "
        "slap bass, country acoustic, orchestral strings, opera, white noise, static, "
        "metallic fizz, muddy sub"
    ),
    "speed_garage": (
        "brass horns, saxophone, trumpet, horn section, 80s disco, cheesy funk guitar, "
        "slap bass, country acoustic, orchestral strings, opera, white noise, static, "
        "metallic fizz, muddy sub"
    ),
    "bassline": (
        "brass horns, saxophone, trumpet, horn section, 80s disco, cheesy funk guitar, "
        "slap bass, country acoustic, orchestral strings, opera, white noise, static, "
        "metallic fizz, muddy sub"
    ),
    "tech_house": (
        "brass horns, saxophone, cheesy edm big room supersaw, 80s disco funk, "
        "country acoustic, orchestral strings, white noise, static, metallic fizz, muddy sub"
    ),
}

_GENRE_DEFAULT_BPM: dict[str, int] = {
    "uk_garage": 132,
    "speed_garage": 136,
    "bassline": 138,
    "tech_house": 128,
}

_GENRE_DEFAULT_KEY: dict[str, str] = {
    "uk_garage": "A minor",
    "speed_garage": "F minor",
    "bassline": "G minor",
    "tech_house": "D minor",
}

_ARTIST_SONIC_PHYSICS: tuple[tuple[str, str], ...] = (
    (
        "interplanetary criminal",
        "raw underground Manchester and London UK garage grit, dusty punchy breakbeat swing, "
        "deep dark dub sub-bass, moody late-night Rhodes chords, pitched soulful vocal cuts",
    ),
    (
        "sammy virji",
        "bouncy shuffled 2-step UK garage groove, gritty rubbery FM wobble bass fills, "
        "crisp snare rolls, chopped R&B vocal ear candy",
    ),
    (
        "fred again..",
        "emotive late-night UK electronic club texture, intimate pitched vocal chops, "
        "warm analog synth swells, crisp shuffled breakbeat percussion",
    ),
    (
        "fred again",
        "emotive late-night UK electronic club texture, intimate pitched vocal chops, "
        "warm analog synth swells, crisp shuffled breakbeat percussion",
    ),
    (
        "joy anonymous",
        "euphoric late-night London warehouse garage energy, soulful vocal loops, "
        "warm Rhodes keys, driving swung drums",
    ),
    (
        "nia archives",
        "lo-fi analog UK breakbeat energy, soulful British female vocals, "
        "warm distorted sub-bass, dusty sampled percussion",
    ),
    (
        "chris stussy",
        "deep hypnotic Dutch minimal tech house groove, warm rounded analog sub-bass, "
        "crisp shuffled micro-percussion, hazy late-night synth chords",
    ),
    (
        "four tet",
        "intricate organic UK electronic percussion, shimmering harp-like plucks, "
        "warm deep sub-bass, hypnotic evolving polyrhythms",
    ),
    (
        "disclosure",
        "sleek modern UK garage and deep house sheen, snappy swung hi-hats, "
        "rubbery analog bassline, lush Rhodes minor-9th stabs, crisp soulful vocals",
    ),
    (
        "overmono",
        "dark cinematic UK rave breakbeat and garage hybrid, haunting pitched vocal phrases, "
        "gritty Reese sub-bass, atmospheric warehouse tension",
    ),
    (
        "conducta",
        "bouncy modern UKG club swing, tight rimshot ghost notes, "
        "rubbery organ and Reese bass bounce, playful chopped vocal hooks",
    ),
    (
        "oppidan",
        "high-energy modern UK garage and bassline crossover, sharp syncopated 2-step drums, "
        "aggressive warped FM bass stabs, tight vocal chops",
    ),
    (
        "skrillex",
        "razor-sharp hyper-clean club drum transients, kinetic UK garage percussion bounce, "
        "bold modulated sub-bass drops, inventive chopped vocal hooks",
    ),
    (
        "pawsa",
        "stripped-back rolling tech house club groove, tight punchy kick and sub lock, "
        "dry funky vocal loops, sharp minimal percussive stabs",
    ),
    (
        "fisher",
        "big-room peak-time tech house drive, rubbery bouncy bass hook, "
        "crisp claps, high-tension risers and explosive club drops",
    ),
    (
        "salute",
        "sunlit euphoric UK garage and French-touch synth warmth, rapid swung 2-step drums, "
        "lush pitched vocal chops, glossy bouncy bassline",
    ),
    (
        "bicep",
        "widescreen dark warehouse breakbeat and garage euphoria, glowing analog arpeggios, "
        "deep rolling sub-bass, hypnotic haunting vocal pads",
    ),
    (
        "burial",
        "rain-soaked South London midnight 2-step garage atmosphere, vinyl crackle, "
        "unquantized rimshots, cavernous pitched R&B vocal ghosts, deep sub-bass",
    ),
    (
        "notion",
        "heavy Bristol bassline and dark UK garage weight, growling Reese and wobble bass, "
        "crisp driving club drums, infectious vocal hook chops",
    ),
    (
        "higgo",
        "smooth melodic London UK garage swing, warm organ chords, "
        "clean rubbery sub-bass, soulful pitch-shifted female vocal cuts",
    ),
    (
        "mph",
        "sleek futuristic UK garage and bassline precision, crisp metallic-free 2-step groove, "
        "tight growling FM bass drops, dark club energy",
    ),
    (
        "ipc",
        "raw underground Manchester and London UK garage grit, dusty punchy breakbeat swing, "
        "deep dark dub sub-bass, moody late-night Rhodes chords, pitched soulful vocal cuts",
    ),
)

_DSP_JARGON_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btarget\s+loudness\s*:\s*-?\d+(?:\.\d+)?\s*lufs\b", re.IGNORECASE),
    re.compile(r"-?\d+(?:\.\d+)?\s*lufs\b", re.IGNORECASE),
    re.compile(r"-?\d+(?:\.\d+)?\s*dbtp\b", re.IGNORECASE),
    re.compile(r"\bcamelot\s*\d{1,2}[ab]\b", re.IGNORECASE),
    re.compile(r"\(\s*\d{1,2}[ab]\s*\)", re.IGNORECASE),
    re.compile(r"\b(?:strict\s+)?mono\s+sub(?:\s*below|\s*<)\s*\d+\s*hz\b", re.IGNORECASE),
    re.compile(r"\(\s*mono\s+sub[^)]*\)", re.IGNORECASE),
    re.compile(r"\b16-bar\s+club\s+drop\s+preview\b", re.IGNORECASE),
    re.compile(r"\bclub_sub_bass\b", re.IGNORECASE),
    re.compile(r"\b(?:below|above|<|>)\s*\d+\s*hz\b", re.IGNORECASE),
    re.compile(
        r"\[(?:GLOBAL_METADATA|VOCAL_DETAILS|SECTION_ARRANGEMENT_EVOLUTION)\]",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:genre|tempo|swing|key|drums|bass\s+design)\s*:\s*", re.IGNORECASE),
)

_INSTRUMENTAL_CUES_RE = re.compile(
    r"\b(?:instrumental(?:\s+only)?|no\s+vocals?|without\s+vocals?|dub\s+mix|"
    r"purely\s+instrumental|beats?\s+only|zero\s+lead\s+vocals?|no\s+lead\s+vocals?|"
    r"strictly\s+instrumental|club\s+dubplate)\b",
    re.IGNORECASE,
)

_VOCAL_CUES_RE = re.compile(
    r"\b(?:vocal|vocals|vocal\s+chop|vocal\s+chops|vocal\s+hook|vocal\s+cuts|"
    r"acapella|a\s*capella|singing|singer|sung|chorus|lyrics|hook|female\s+voice|"
    r"male\s+voice|r&b\s+vocal|soulful\s+vocal|mc|rap|spoken\s+word|diva)\b",
    re.IGNORECASE,
)

_LIKELIKE_CONNECTOR_RE = re.compile(
    r"\b(?:inspired\s+by|in\s+the\s+style\s+of|sounds?\s+like|like|meets|x)\s*(?=,|\.|;|$|\band\b)",
    re.IGNORECASE,
)

_META_LYRIC_BANNED_RE = re.compile(
    r"\b(?:"
    r"two[\s-]?step|2[\s-]?step|wobble|sub[\s-]?bass|bass\s*line|bassline|"
    r"uk\s*garage|ukg|speed\s*garage|tech\s*house|bpm|reese|808|909|dj|"
    r"reload|wheel\s*up|spin\s+it\s+back|lufs|dbtp|camelot|kick\s*drum|"
    r"hi[\s-]?hat|snare\s*roll|drop\s+the\s+bass|feel\s+the\s+bass|"
    r"step\s+to\s+the\s+bass|heavy\s+sub|dubplate|synthesizer|sidechain|"
    r"compressor|frequency|hertz|\d+\s*hz"
    r")\b",
    re.IGNORECASE,
)

_CLICHE_LYRIC_BANNED_RE = re.compile(
    r"\b(?:"
    r"city\s+lights?|"
    r"neon\s+(?:glow|lights?|nights?|flashing)|"
    r"shadows?\s+(?:creep|dancing|collide|linger)|"
    r"stories\s+left\s+untold|"
    r"velvet\s+dark|"
    r"silver\s+haze|"
    r"skyline\s+(?:burns|turns\s+to\s+gold)|"
    r"fading\s+light|"
    r"echo\s+in\s+the\s+dark|"
    r"cross\s+that\s+line|"
    r"lose\s+control"
    r")\b",
    re.IGNORECASE,
)

_CLEAN_HUMAN_HOOK_LINES: dict[str, tuple[str, ...]] = {
    "uk_garage": (
        "Hold me close till the room goes dark",
        "Don't let go, bring it back to me",
        "Stay right here, keep it moving",
        "Right here, right now, don't walk away",
        "Pull me closer, feel that rush",
        "All night long, never stop the motion",
    ),
    "speed_garage": (
        "Take me higher, don't stop now",
        "Hands up high, feel the heat right now",
        "Stay right here, keep it moving",
        "Pull me closer, never look back",
        "All night long, own the floor",
        "Right here, right now, don't let go",
    ),
    "bassline": (
        "Hands up high, feel the heat right now",
        "Locked in together, never slow it down",
        "Don't let go, bring it back to me",
        "Stay right here, keep it moving",
        "All night long, shake the floor",
        "Right here, right now, turn it up",
    ),
    "tech_house": (
        "Stay right here, keep it moving",
        "All night long, never stop the motion",
        "Closer now, forget the time",
        "Don't stop now, stay in the pocket",
        "Right here, right now, feel the heat",
        "After hours, keep it rolling",
    ),
}

_CLEAN_HUMAN_ADLIBS: dict[str, tuple[str, ...]] = {
    "uk_garage": (
        "(Hold me close, don't let go)",
        "(All night, stay right here)",
        "(Bring it back, right now)",
    ),
    "speed_garage": (
        "(Higher, higher, don't stop now)",
        "(Stay with me, all night long)",
        "(Closer now, don't let go)",
    ),
    "bassline": (
        "(Right now, keep it moving)",
        "(All night, don't slow down)",
        "(Closer, closer, feel the heat)",
    ),
    "tech_house": (
        "(Keep it moving, all night)",
        "(Don't stop, stay right here)",
        "(Closer now, right now)",
    ),
}


def _sanitize_meta_lyrics(lyrics_with_tags: str, genre_key: str) -> str:
    """Replace meta buzzwords and overused AI pop cliches while preserving [Bracket] tags."""
    if not lyrics_with_tags or not lyrics_with_tags.strip():
        return lyrics_with_tags
    bank = _CLEAN_HUMAN_HOOK_LINES.get(genre_key, _CLEAN_HUMAN_HOOK_LINES["uk_garage"])
    adlibs = _CLEAN_HUMAN_ADLIBS.get(genre_key, _CLEAN_HUMAN_ADLIBS["uk_garage"])
    line_idx = 0
    adlib_idx = 0
    cleaned_lines: list[str] = []
    for raw_line in lyrics_with_tags.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("["):
            cleaned_lines.append(raw_line)
            continue
        if _META_LYRIC_BANNED_RE.search(stripped) or _CLICHE_LYRIC_BANNED_RE.search(stripped):
            if stripped.startswith("(") and stripped.endswith(")"):
                cleaned_lines.append(adlibs[adlib_idx % len(adlibs)])
                adlib_idx += 1
            else:
                cleaned_lines.append(bank[line_idx % len(bank)])
                line_idx += 1
        else:
            cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def _enforce_club_vocal_sparsity(lyrics_with_tags: str, genre_key: str) -> str:
    """Trim verbose pop-ballad LLM lyrics into sparse underground club hooks & clean DJ breaks."""
    if not lyrics_with_tags or not lyrics_with_tags.strip():
        return lyrics_with_tags
    lines = lyrics_with_tags.splitlines()
    sung_count = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("["))
    if sung_count <= 14:
        return lyrics_with_tags

    max_per_section = 1 if genre_key == "tech_house" else 2
    out_lines: list[str] = []
    current_section_is_dj_break = False
    section_sung = 0
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if stripped.startswith("["):
            low_tag = stripped.lower()
            current_section_is_dj_break = low_tag.startswith("[intro") or low_tag.startswith(
                "[outro"
            )
            section_sung = 0
            out_lines.append(raw_line)
            continue
        if current_section_is_dj_break:
            continue
        if section_sung < max_per_section:
            out_lines.append(raw_line)
            section_sung += 1
    return "\n".join(out_lines).strip()


_GENRE_PRODUCER_TEMPLATES: dict[str, dict[str, str]] = {
    "uk_garage": {
        "caption_base": (
            "Modern dark London UK garage club track, skippy swung 2-step drums, crisp tight "
            "rimshots and shuffled hi-hats, deep warped FM wobble bass and warm Reese sub-bass, "
            "moody Rhodes minor-9th chords, underground warehouse late-night atmosphere, "
            "clean punchy modern club mix"
        ),
        "vocal_addition": (
            ", sparse dry pitch-shifted UK female vocal chops and minimal underground hook phrases"
        ),
        "instrumental_addition": ", purely instrumental dub club groove with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 16-Bar Swung 2-Step Hats, Filtered Rhodes Chords, Sub Pulse]\n"
            "\n"
            "[Build - Snare Rolls, Pitch-Shifted Vocal Chop Tease, Rising Tension]\n"
            "(Hold me close, don't let go)\n"
            "\n"
            "[Drop 1 - Instrumental Swung 2-Step Groove, Warped FM Bass, Sparse Vocal Chops]\n"
            "Hold me close till the room goes dark\n"
            "(All night, stay right here)\n"
            "\n"
            "[Breakdown - Moody Rhodes Minor-9th Chords, Minimal Vocal Hook, Dub Space]\n"
            "Don't let go, bring it back to me\n"
            "\n"
            "[Drop 2 - Heavy Reese Bass Switch-Up, Crisp Rimshot Pocket, Chopped Hook]\n"
            "Hold me close till the room goes dark\n"
            "(Bring it back, right now)\n"
            "\n"
            "[Outro - Pure Instrumental Stripped 2-Step Drums, Deep Sub Tail]"
        ),
        "lyrics_instrumental": (
            "[Intro - Swung 2-Step Hats, Filtered Dark Rhodes, Deep Sub Pulse]\n"
            "\n"
            "[Groove A - Skippy 2-Step Drums, Crisp Rimshots, Rolling Reese Sub-Bass]\n"
            "\n"
            "[Build - Tight Snare Roll, Filtered Stabs, Rising Club Tension]\n"
            "\n"
            "[Drop 1 - Heavy Warped FM Wobble Bass, Punchy 2-Step Pocket, Moody Chords]\n"
            "\n"
            "[Breakdown - Moody Rhodes Minor-9th Progression, Minimal Sub Hum]\n"
            "\n"
            "[Drop 2 - Switch-Up Growling Bassline, Driving Shuffled Percussion]\n"
            "\n"
            "[Outro - Stripped Club Drums and Sub Tail]"
        ),
    },
    "speed_garage": {
        "caption_base": (
            "Modern dark UK speed garage club weapon, driving four-on-the-floor kick with swung "
            "offbeat hats and crisp claps, aggressive warped Reese bassline and sweeping sub-bass, "
            "underground warehouse organ stabs, dark energetic late-night rave mix"
        ),
        "vocal_addition": ", sparse pitched UK diva vocal chops and tight club hook",
        "instrumental_addition": ", purely instrumental dub weapon with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 16-Bar 4x4 Kick, Swung Offbeat Hats, Filtered Organ Stab]\n"
            "\n"
            "[Build - Snare Build, Warped Reese Filter Sweep, Vocal Chop Tease]\n"
            "(Right now, don't stop now)\n"
            "\n"
            "[Drop 1 - Instrumental Warped Reese Bass, 4x4 Speed Garage Kick, Sparse Vocal Chops]\n"
            "Take me higher, don't stop now\n"
            "(Higher, higher, don't stop now)\n"
            "\n"
            "[Breakdown - Dark Organ Chords, Minimal Vocal Echo, Warehouse Tension]\n"
            "Pull me closer, never look back\n"
            "\n"
            "[Drop 2 - Aggressive Bass Switch-Up, Crisp Offbeat Claps, Chopped Hook]\n"
            "Take me higher, don't stop now\n"
            "(Closer now, don't let go)\n"
            "\n"
            "[Outro - Pure Instrumental Driving 4x4 Drums and Filtered Sub-Bass]"
        ),
        "lyrics_instrumental": (
            "[Intro - Driving 4x4 Kick, Swung Hats, Dark Organ Pulse]\n"
            "\n"
            "[Build - Snare Roll, Sweeping Reese Filter, Warehouse Tension]\n"
            "\n"
            "[Drop 1 - Warped Reese Bassline, Punchy 4x4 Speed Garage Drums]\n"
            "\n"
            "[Breakdown - Filtered Organ Stabs, Deep Sub Hum]\n"
            "\n"
            "[Drop 2 - Heavy Modulated Reese Switch-Up, Full Club Drums]\n"
            "\n"
            "[Outro - Clean 4x4 Drum Pocket and Sub Tail]"
        ),
    },
    "bassline": {
        "caption_base": (
            "High-energy UK Sheffield bassline club banger, punchy four-on-the-floor kick, "
            "razor-sharp hi-hats and snappy claps, gritty modulated FM wobble bass lead and deep "
            "sub-bass, dark rave synth stabs, crisp modern underground club master"
        ),
        "vocal_addition": ", sparse pitched UK vocal hook chops and sharp club refrain",
        "instrumental_addition": ", purely instrumental club bassline weapon with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 16-Bar Punchy 4x4 Kick, Crisp Hats, Filtered Bass Tease]\n"
            "\n"
            "[Build - Rapid Snare Roll, Rising Synth Pitch, Vocal Chop Tease]\n"
            "(Right now, keep it moving)\n"
            "\n"
            "[Drop 1 - Instrumental Gritty FM Bass, Driving 4x4 Drums, Sparse Vocal Chops]\n"
            "Hands up high, feel the heat right now\n"
            "(All night, don't slow down)\n"
            "\n"
            "[Breakdown - Dark Rave Synth Chords, Minimal Chopped Hook]\n"
            "Locked in together, never slow it down\n"
            "\n"
            "[Drop 2 - Dirtier Bass Switch-Up, Snappy Claps, Chopped Refrain]\n"
            "Hands up high, feel the heat right now\n"
            "(Closer, closer, feel the heat)\n"
            "\n"
            "[Outro - Pure Instrumental Tight 4x4 Drums and Deep Sub Fade]"
        ),
        "lyrics_instrumental": (
            "[Intro - Punchy 4x4 Kick, Crisp Percussive Hats]\n"
            "\n"
            "[Build - Rapid Snare Roll, Rising FM Bass Filter]\n"
            "\n"
            "[Drop 1 - Gritty Modulated FM Wobble Bass, Driving 4x4 Kick and Claps]\n"
            "\n"
            "[Breakdown - Dark Underground Synth Stabs, Sub Pulse]\n"
            "\n"
            "[Drop 2 - Aggressive Wobble Bass Switch-Up, Full Drum Groove]\n"
            "\n"
            "[Outro - Stripped 4x4 Kick and Hats]"
        ),
    },
    "tech_house": {
        "caption_base": (
            "Hypnotic modern underground tech house club groove, tight punchy four-on-the-floor "
            "kick, rolling warm analog sub-bassline, crisp minimal shuffled tops and shaker "
            "percussion, moody dark synth stabs, sleek club mix"
        ),
        "vocal_addition": ", ultra-sparse dry deadpan spoken club vocal refrain and micro-chops",
        "instrumental_addition": ", purely instrumental hypnotic club groove with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 16-Bar Tight 4x4 Kick, Minimal Shuffled Hats, Subtle Sub]\n"
            "\n"
            "[Groove A - Rolling Analog Bassline, Crisp Claps, Dry Spoken Micro-Refrain]\n"
            "Stay right here, keep it moving\n"
            "\n"
            "[Build - Filtered Synth Stab, Snare Tension, Chopped Spoken Repeat]\n"
            "(Keep it moving, all night)\n"
            "\n"
            "[Drop 1 - Instrumental Rolling Tech House Bass, Punchy Kick, Sparse Spoken Hook]\n"
            "After hours, keep it rolling\n"
            "(Don't stop, stay right here)\n"
            "\n"
            "[Breakdown - Dark Minimal Chords, Dry Echoing Whisper]\n"
            "Closer now, right now\n"
            "\n"
            "[Drop 2 - Deep Analog Bass Switch, Crisp Percussion, Minimal Spoken Chop]\n"
            "Stay right here, keep it moving\n"
            "\n"
            "[Outro - Pure Instrumental Stripped Minimal Tech House Drums and Rolling Sub]"
        ),
        "lyrics_instrumental": (
            "[Intro - Tight 4x4 Kick, Minimal Shuffled Hats, Crisp Shaker]\n"
            "\n"
            "[Groove A - Rolling Analog Sub-Bassline, Dry Percussive Stabs]\n"
            "\n"
            "[Build - Filtered Minimal Synth Swell, Tight Snare Build]\n"
            "\n"
            "[Drop 1 - Full Rolling Tech House Groove, Punchy Sub-Kick Lock]\n"
            "\n"
            "[Breakdown - Moody Dark Synth Chords, Minimal Percussion]\n"
            "\n"
            "[Drop 2 - Elevated Rolling Bassline, Crisp Offbeat Claps]\n"
            "\n"
            "[Outro - Clean Minimal Drums and Sub Tail]"
        ),
    },
}


@dataclass(frozen=True)
class SongwriterPlan:
    """Model-native musical plan consumed by ACE-Music V1 Flash, Lyria 4, and ACE-Step 1.5."""

    producer_caption: str
    lyrics_with_tags: str
    is_instrumental: bool
    bpm: int
    keyscale: str
    timesignature: str = "4"
    language: str = "en"
    duration_sec: float = 120.0
    negative_prompt: str = ""
    source: Literal["gemini_songwriter", "deterministic_genre_blueprint"] = (
        "deterministic_genre_blueprint"
    )

    def to_flash_plan_yaml(self) -> str:
        """Render clean one-line-per-field plan compatible with `acemusic run --plan <file>`."""
        clean_caption = " ".join(self.producer_caption.replace("\n", " ").split()).strip()
        lines = [
            f"bpm: {int(max(60, min(200, self.bpm)))}",
            f"caption: {clean_caption}",
            f"duration: {int(max(15, min(600, round(float(self.duration_sec)))))}",
            f"keyscale: {self.keyscale.strip() or 'A minor'}",
            f"timesignature: {str(self.timesignature or '4').strip() or '4'}",
        ]
        if not self.is_instrumental:
            lines.insert(4, f"language: {self.language.strip() or 'en'}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "producer_caption": self.producer_caption,
            "lyrics_with_tags": self.lyrics_with_tags,
            "is_instrumental": self.is_instrumental,
            "bpm": self.bpm,
            "keyscale": self.keyscale,
            "timesignature": self.timesignature,
            "language": self.language,
            "duration_sec": round(float(self.duration_sec), 2),
            "negative_prompt": self.negative_prompt,
            "source": self.source,
        }


def _load_catalog_artist_names() -> tuple[str, ...]:
    """Load catalog artist names fail-softly without circular import failures."""
    try:
        from packages.orchestrator.producer_director import load_artist_dna_catalog

        return load_artist_dna_catalog().all_artist_names()
    except Exception:
        return ()


def _strip_dsp_jargon(text: str) -> str:
    """Remove robotic DSP engineering tokens that confuse neural music models."""
    cleaned = str(text or "")
    for pat in _DSP_JARGON_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = cleaned.replace("|", ", ")
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s*\.\s*\.+", ". ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;.")
    return cleaned


def scrub_artist_names_to_sonic_physics(text: str) -> str:
    """Translate known producer/artist names into concrete sonic traits and scrub any leftovers."""
    if not text or not text.strip():
        return ""
    scrubbed = str(text)
    replaced_any = False
    for artist, sonic_desc in _ARTIST_SONIC_PHYSICS:
        # Match whole phrase case-insensitively (including punctuation like "Fred again..")
        escaped = re.escape(artist)
        pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        if pat.search(scrubbed):
            scrubbed = pat.sub(sonic_desc, scrubbed)
            replaced_any = True

    # Also strip any remaining artist names present in config/producer_artist_dna.yaml
    for catalog_name in _load_catalog_artist_names():
        clean_name = str(catalog_name or "").strip()
        if not clean_name:
            continue
        pat = re.compile(rf"(?<!\w){re.escape(clean_name)}(?!\w)", re.IGNORECASE)
        if pat.search(scrubbed):
            scrubbed = pat.sub("underground club sound", scrubbed)
            replaced_any = True

    if replaced_any:
        # Clean orphaned connectors like "inspired by , " or "like and "
        scrubbed = _LIKELIKE_CONNECTOR_RE.sub("", scrubbed)
        scrubbed = re.sub(
            r"\b(?:inspired\s+by|in\s+the\s+style\s+of|sounds?\s+like|like)\s+",
            "featuring ",
            scrubbed,
            flags=re.IGNORECASE,
        )

    scrubbed = re.sub(r"\s*,\s*,+", ", ", scrubbed)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip(" ,;.")
    return scrubbed


def _trim_caption_cleanly(text: str, *, max_chars: int = MAX_PRODUCER_CAPTION_CHARS) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip(" ,;.")
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    for sep in (". ", "; ", ", ", " "):
        cut = window.rfind(sep)
        if cut >= int(max_chars * 0.65):
            return window[:cut].strip(" ,;.")
    return window.strip(" ,;.")


def _merge_negative_prompts(genre_key: str, *extras: str) -> str:
    base = GENRE_ANTI_CHEESE_NEGATIVES.get(genre_key, GENRE_ANTI_CHEESE_NEGATIVES["uk_garage"])
    seen: list[str] = []
    for block in (base, *extras):
        for token in str(block or "").split(","):
            norm = " ".join(token.split()).strip().lower()
            if norm and norm not in seen:
                seen.append(norm)
    return ", ".join(seen)


def _detect_wants_instrumental(creative_prompt: str, explicit_lyrics: str) -> bool:
    if explicit_lyrics.strip():
        return explicit_lyrics.strip().lower() in ("[instrumental]", "instrumental")
    prompt_text = creative_prompt or ""
    if _INSTRUMENTAL_CUES_RE.search(prompt_text):
        return True
    if _VOCAL_CUES_RE.search(prompt_text):
        return False
    # Modern UKG/House club bangers sound far more authentic with tasteful vocal hooks/chops
    # unless the user explicitly requested an instrumental/dub mix.
    return False


def _wrap_explicit_lyrics(raw_lyrics: str, genre_key: str) -> str:
    cleaned = raw_lyrics.strip()
    if not cleaned:
        return ""
    if "[" in cleaned and "]" in cleaned:
        return cleaned
    genre_label = genre_key.replace("_", " ").title()
    return (
        f"[Intro - Filtered {genre_label} Groove]\n\n"
        f"[Drop 1 - Full Club Beat, Crisp Vocal Lead]\n{cleaned}\n\n"
        f"[Breakdown - Moody Chords, Atmospheric Space]\n\n"
        f"[Drop 2 - Heavy Bass Switch-Up, Stacked Hook]\n{cleaned}\n\n"
        f"[Outro - Stripped Club Drums]"
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_deterministic_blueprint(
    *,
    creative_prompt: str,
    genre_key: str,
    resolved_bpm: int,
    resolved_key: str,
    duration_sec: float,
    explicit_lyrics: str,
    taste_profile: LearnedProducerProfile | None,
    cluster_blueprint: str,
    is_remix: bool = False,
    pre_clean_vocals: bool = False,
) -> SongwriterPlan:
    template = _GENRE_PRODUCER_TEMPLATES.get(genre_key, _GENRE_PRODUCER_TEMPLATES["uk_garage"])
    has_explicit_lyrics = bool(explicit_lyrics.strip())
    explicit_inst_requested = _INSTRUMENTAL_CUES_RE.search(creative_prompt or "") is not None
    explicit_vocal_requested = _VOCAL_CUES_RE.search(creative_prompt or "") is not None

    if is_remix:
        if has_explicit_lyrics:
            is_instrumental = explicit_lyrics.strip().lower() in ("[instrumental]", "instrumental")
        elif explicit_inst_requested or (pre_clean_vocals and not explicit_vocal_requested):
            is_instrumental = True
        else:
            # Keep vocal-aware remix mode without inventing conflicting new sung lyrics
            is_instrumental = False
    else:
        is_instrumental = _detect_wants_instrumental(creative_prompt, explicit_lyrics)

    scrubbed_user = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(creative_prompt))
    parts: list[str] = []
    if scrubbed_user:
        parts.append(scrubbed_user[:240])
    parts.append(template["caption_base"])
    if is_remix and not has_explicit_lyrics and not is_instrumental and not pre_clean_vocals:
        parts.append(
            "re-groove drums, rolling sub-bass, and warm chords tightly around the original "
            "vocal hook"
        )
    else:
        parts.append(
            template["instrumental_addition"].lstrip(", ")
            if is_instrumental
            else template["vocal_addition"].lstrip(", ")
        )

    if cluster_blueprint.strip():
        clean_cluster = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(cluster_blueprint))
        if clean_cluster:
            parts.append(clean_cluster[:120])

    if taste_profile is not None and taste_profile.positive_traits:
        clean_traits = [
            _strip_dsp_jargon(t) for t in taste_profile.positive_traits[:3] if _strip_dsp_jargon(t)
        ]
        if clean_traits:
            parts.append(", ".join(clean_traits))

    caption = _trim_caption_cleanly(", ".join(p.strip(" ,.") for p in parts if p.strip(" ,.")))
    # Final defense: strip any residual DSP jargon or artist names
    caption = _trim_caption_cleanly(_strip_dsp_jargon(scrub_artist_names_to_sonic_physics(caption)))

    if has_explicit_lyrics and not is_instrumental:
        lyrics = _wrap_explicit_lyrics(explicit_lyrics, genre_key)
    elif is_instrumental or (is_remix and not has_explicit_lyrics):
        # On remixes without explicit lyrics, emit clean structural arrangement tags ONLY so
        # the model preserves the original track's vocal hook instead of hallucinating clashing
        # second-vocal lyrics over it.
        lyrics = template["lyrics_instrumental"]
    else:
        lyrics = _sanitize_meta_lyrics(template["lyrics_vocal"], genre_key)

    learned_avoids = (
        ", ".join(taste_profile.negative_avoidances[:4])
        if (taste_profile is not None and taste_profile.negative_avoidances)
        else ""
    )
    negative_prompt = _merge_negative_prompts(genre_key, learned_avoids)

    return SongwriterPlan(
        producer_caption=caption,
        lyrics_with_tags=lyrics,
        is_instrumental=is_instrumental,
        bpm=resolved_bpm,
        keyscale=resolved_key,
        timesignature="4",
        language="instrumental" if is_instrumental else "en",
        duration_sec=max(15.0, min(600.0, float(duration_sec))),
        negative_prompt=negative_prompt,
        source="deterministic_genre_blueprint",
    )


def plan_song_blueprint(
    *,
    creative_prompt: str = "",
    target_genre: str = "uk_garage",
    bpm: float | None = None,
    key_musical: str = "",
    duration_sec: float = 120.0,
    explicit_lyrics: str = "",
    taste_profile: LearnedProducerProfile | None = None,
    cluster_blueprint: str = "",
    is_private_unreleased: bool = True,
    is_remix: bool = False,
    pre_clean_vocals: bool = False,
    env: Mapping[str, str] | None = None,
    gemini_client: Any | None = None,
) -> SongwriterPlan:
    """Translate a short producer vibe into a model-native `SongwriterPlan`.

    Calls Gemini (`gemini-helium`, fallback `gemini-3.5-flash-lite`) when `GEMINI_API_KEY`
    is set and `is_private_unreleased=False` (or an explicit `gemini_client` is injected),
    falling back seamlessly to a studio-crafted deterministic genre blueprint offline.
    """
    genre_key = (target_genre or "uk_garage").strip().lower()
    if genre_key not in GENRE_ANTI_CHEESE_NEGATIVES:
        genre_key = "uk_garage"

    default_bpm = _GENRE_DEFAULT_BPM.get(genre_key, 132)
    resolved_bpm = default_bpm
    if bpm is not None:
        with contextlib.suppress(TypeError, ValueError):
            parsed_bpm = round(float(bpm))
            if 60 <= parsed_bpm <= 200:
                resolved_bpm = parsed_bpm

    resolved_key = (key_musical or "").strip() or _GENRE_DEFAULT_KEY.get(genre_key, "A minor")
    resolved_duration = max(15.0, min(600.0, float(duration_sec or 120.0)))

    fallback_plan = _build_deterministic_blueprint(
        creative_prompt=creative_prompt,
        genre_key=genre_key,
        resolved_bpm=resolved_bpm,
        resolved_key=resolved_key,
        duration_sec=resolved_duration,
        explicit_lyrics=explicit_lyrics,
        taste_profile=taste_profile,
        cluster_blueprint=cluster_blueprint,
        is_remix=is_remix,
        pre_clean_vocals=pre_clean_vocals,
    )

    source_env = env if env is not None else os.environ
    api_key = str(source_env.get("GEMINI_API_KEY") or "").strip()
    can_call_gemini = gemini_client is not None or (not is_private_unreleased and bool(api_key))
    if not can_call_gemini:
        return fallback_plan

    client = gemini_client
    if client is None:
        try:
            genai_mod = importlib.import_module("google.genai")
            client = genai_mod.Client(api_key=api_key)
        except Exception:
            return fallback_plan

    scrubbed_vibe = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(creative_prompt))
    taste_hints = (
        ", ".join(taste_profile.positive_traits[:5])
        if (taste_profile is not None and taste_profile.positive_traits)
        else ""
    )
    want_instrumental = fallback_plan.is_instrumental
    has_explicit_lyrics = bool(explicit_lyrics.strip())

    if is_remix and not has_explicit_lyrics:
        lyrics_rule = (
            "This is a REMIX of an existing audio track. Lock bpm and keyscale strictly to the "
            "supplied Target BPM and Target key so there is zero tempo or harmonic clash with "
            "the source audio. Emit ONLY square-bracket section tags with arrangement notes "
            "([Intro - ...], [Build - ...], [Drop 1 - ...], [Breakdown - ...], [Drop 2 - ...], "
            "[Outro - ...]) and ZERO invented new sung lyrics so the original track's vocals stay "
            "clean without vocal-doubling clashes. "
            + (
                "Set is_instrumental=true."
                if want_instrumental
                else "Keep vocal-aware club production wording in producer_caption (re-grooving "
                "drums, rolling sub-bass, and warm chords tightly around the original vocal hook) "
                "and set is_instrumental=false."
            )
        )
    elif want_instrumental:
        lyrics_rule = (
            "The user requested an INSTRUMENTAL track: emit ONLY bracketed section tags with "
            "arrangement notes and ZERO sung lines, and set is_instrumental=true."
        )
    else:
        tech_house_note = (
            "For tech house, keep vocals ultra-sparse: deadpan spoken or chanted 2-5 word "
            "hypnotic club refrains (max 1 line per active section, NEVER a pop or R&B ballad).\n"
            if genre_key == "tech_house"
            else ""
        )
        lyrics_rule = (
            "UNDERGROUND CLUB-FIRST VOCAL DENSITY: Keep [Intro - ...] and [Outro - ...] 100% "
            "INSTRUMENTAL (ZERO sung lines in Intro or Outro so DJs can beat-match cleanly). "
            "Do NOT write full 4-line pop/R&B verses. Write ONLY 6 to 10 short, punchy club "
            "vocal hook/chop lines + (ad-libs) across the ENTIRE track, leaving spacious "
            "instrumental groove pockets between hooks, and set is_instrumental=false.\n"
            + tech_house_note
            + "2b. ZERO META PRODUCTION BUZZWORDS & ZERO AI CLICHES IN SUNG LYRICS: Technical "
            "arrangement terms (2-step, wobble, Reese, sub-bass, reload) belong ONLY inside "
            "[Bracketed Section Headers]. NEVER sing genre/gear words ('two-step', 'wobble', "
            "'bassline', 'sub-bass', 'BPM', 'Reese', '808', 'DJ', 'reload') AND NEVER use "
            "overused AI lyric cliches ('city lights', 'neon night', 'neon glow', 'shadows creep', "
            "'stories left untold', 'velvet dark', 'silver haze', 'lose control'). Keep hooks "
            "short, direct, and club-authentic."
        )

    instruction = (
        "You are a Grammy-level underground UK Garage, Speed Garage, Bassline, and Tech House "
        "record producer and songwriter writing a structured prompt for ACE-Music V1 Flash, "
        "ACE-Step 1.5 XL-SFT, and Google Lyria 4.\n"
        "Return ONLY valid JSON with exact keys: producer_caption, lyrics_with_tags, "
        "is_instrumental, bpm, keyscale, negative_prompt.\n"
        "STRICT RULES:\n"
        "1. producer_caption: 200 to 380 characters of vivid, concrete musical description "
        "(subgenre groove, drum transient feel, bass synthesis like warped FM wobble or dark "
        "Reese sub, Rhodes/organ chords, vocal timbre/chop delivery, mix warmth). "
        "NEVER include artist names (translate them into pure sound physics). "
        "NEVER include DSP spec jargon like LUFS, dBTP, Camelot, Hz cutoffs, or '16-bar preview'.\n"
        "2. lyrics_with_tags: Use square-bracket section tags with arrangement notes like "
        "[Intro - ...], [Build - ...], [Drop 1 - ...], [Breakdown - ...], "
        "[Drop 2 - ...], [Outro - ...]. "
        + lyrics_rule
        + "\n3. negative_prompt: comma-separated list excluding cheesy 80s brass/sax/disco/funk "
        "and static/metallic artifacts.\n"
        f"Mode: {'REMIX of existing audio track' if is_remix else 'Create Original track'}\n"
        f"Target genre: {genre_key.replace('_', ' ')}\n"
        f"Target BPM: {resolved_bpm}\n"
        f"Target key: {resolved_key}\n"
        f"Target duration_sec: {round(resolved_duration)}\n"
        f"Producer vibe: {scrubbed_vibe or genre_key.replace('_', ' ') + ' club banger'}\n"
        + (
            f"Explicit user lyrics to incorporate:\n{explicit_lyrics.strip()}\n"
            if has_explicit_lyrics
            else ""
        )
        + (
            f"Reference sound traits: {_strip_dsp_jargon(cluster_blueprint)[:220]}\n"
            if cluster_blueprint.strip()
            else ""
        )
        + (f"Producer taste preferences: {taste_hints}\n" if taste_hints else "")
    )

    parsed: dict[str, Any] | None = None
    for model_name in DEFAULT_SONGWRITER_MODELS:
        try:
            gen_kwargs: dict[str, Any] = {
                "model": model_name,
                "contents": instruction,
            }
            try:
                types_mod = importlib.import_module("google.genai.types")
                cfg_cls = getattr(types_mod, "GenerateContentConfig", None)
                if cfg_cls is not None:
                    gen_kwargs["config"] = cfg_cls(
                        response_mime_type="application/json",
                        temperature=0.7,
                    )
            except Exception:
                pass

            resp = client.models.generate_content(**gen_kwargs)
            resp_text = str(getattr(resp, "text", "") or "")
            parsed = _extract_json_object(resp_text)
            if parsed is not None:
                break
        except Exception:
            continue

    if not parsed:
        return fallback_plan

    raw_caption = str(parsed.get("producer_caption") or "").strip()
    sanitized_caption = _trim_caption_cleanly(
        _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(raw_caption))
    )
    if len(sanitized_caption) < 40:
        sanitized_caption = fallback_plan.producer_caption

    parsed_inst = bool(parsed.get("is_instrumental", want_instrumental))
    if has_explicit_lyrics and not want_instrumental:
        parsed_inst = False
    elif want_instrumental:
        parsed_inst = True
    elif is_remix and not has_explicit_lyrics:
        # Preserve vocal-aware remix flag consistently with fallback_plan
        parsed_inst = want_instrumental

    raw_lyrics = str(parsed.get("lyrics_with_tags") or "").strip()
    if has_explicit_lyrics and not parsed_inst:
        final_lyrics = (
            raw_lyrics
            if (
                "[" in raw_lyrics
                and explicit_lyrics.strip().splitlines()[0][:18].lower() in raw_lyrics.lower()
            )
            else _wrap_explicit_lyrics(explicit_lyrics, genre_key)
        )
    elif is_remix and not has_explicit_lyrics:
        # Strictly strip any invented sung lyric lines on remixes — keep ONLY bracketed
        # section arrangement tags so original vocals are never clashed with hallucinated text.
        tag_lines = [
            ln.strip()
            for ln in raw_lyrics.splitlines()
            if ln.strip().startswith("[") and ln.strip().endswith("]")
        ]
        final_lyrics = (
            "\n\n".join(tag_lines) if len(tag_lines) >= 2 else fallback_plan.lyrics_with_tags
        )
    elif raw_lyrics and "[" in raw_lyrics:
        final_lyrics = (
            raw_lyrics
            if parsed_inst
            else _enforce_club_vocal_sparsity(
                _sanitize_meta_lyrics(raw_lyrics, genre_key), genre_key
            )
        )
    else:
        final_lyrics = fallback_plan.lyrics_with_tags

    out_bpm = resolved_bpm
    if not is_remix and parsed.get("bpm") is not None:
        with contextlib.suppress(TypeError, ValueError):
            cand_bpm = round(float(parsed["bpm"]))
            if 60 <= cand_bpm <= 200:
                out_bpm = cand_bpm

    out_key = resolved_key
    if not is_remix:
        cand_key = str(parsed.get("keyscale") or "").strip()
        # Guard against Camelot code sneaking into keyscale
        if cand_key and not re.fullmatch(r"\d{1,2}[ABab]", cand_key):
            out_key = cand_key

    out_negative = _merge_negative_prompts(
        genre_key,
        str(parsed.get("negative_prompt") or ""),
        fallback_plan.negative_prompt,
    )

    return SongwriterPlan(
        producer_caption=sanitized_caption,
        lyrics_with_tags=final_lyrics,
        is_instrumental=parsed_inst,
        bpm=out_bpm,
        keyscale=out_key,
        timesignature="4",
        language="instrumental" if parsed_inst else "en",
        duration_sec=resolved_duration,
        negative_prompt=out_negative,
        source="gemini_songwriter",
    )
