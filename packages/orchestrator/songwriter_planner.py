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

from packages.orchestrator.hit_dna import (
    MelodicDensity,
    VocalMode,
    build_hit_lyrics_template,
    contains_ai_lyric_cliche_or_stage_leak,
    enforce_vocal_mode_sparsity,
    get_melodic_density_spec,
    get_vocal_mode_spec,
    pick_conversational_micro_hook,
    resolve_melodic_density,
    resolve_vocal_mode,
    strip_melodic_chords_from_caption,
)
from packages.orchestrator.taste_learner import LearnedProducerProfile

DEFAULT_SONGWRITER_MODELS: tuple[str, ...] = (
    "gemini-helium",
    "gemini-3.5-flash-lite",
)
MAX_PRODUCER_CAPTION_CHARS = 420

GENRE_ANTI_CHEESE_NEGATIVES: dict[str, str] = {
    "uk_garage": (
        "dubstep, brostep, riddim, half-time snare, halftime dubstep, screeching wobble bass, "
        "aggressive bass music growl, broken 2-step beat, missing kick drum, dark industrial "
        "noise, brass horns, saxophone, trumpet, 80s disco, cheesy funk guitar, slap bass, "
        "country acoustic, orchestral strings, opera, white noise, static, metallic fizz, muddy sub"
    ),
    "speed_garage": (
        "dubstep, brostep, riddim, half-time snare, halftime dubstep, screeching wobble bass, "
        "aggressive brostep growl, broken 2-step beat, dark industrial noise, brass horns, "
        "saxophone, trumpet, 80s disco, cheesy funk guitar, slap bass, country acoustic, "
        "orchestral strings, opera, white noise, static, metallic fizz, muddy sub"
    ),
    "bassline": (
        "brostep, riddim, half-time dubstep, screeching metal distortion, brass horns, saxophone, "
        "trumpet, 80s disco, cheesy funk guitar, slap bass, country acoustic, orchestral strings, "
        "opera, white noise, static, metallic fizz, muddy sub"
    ),
    "tech_house": (
        "dubstep, brostep, half-time beat, brass horns, saxophone, cheesy edm big room supersaw, "
        "80s disco funk, country acoustic, orchestral strings, white noise, static, metallic fizz, "
        "muddy sub"
    ),
}

_GENRE_DEFAULT_BPM: dict[str, int] = {
    "uk_garage": 134,
    "speed_garage": 136,
    "bassline": 136,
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
        "raw 90s vinyl 4x4 UK garage bounce, punchy four-on-the-floor kick, claps on 2 and 4, "
        "warm deep dub sub-bass, sparse Rhodes chords, pitched soulful vocal cuts",
    ),
    (
        "sammy virji",
        "modern 2026 upbeat 4x4 nu-UK garage bounce, tight four-on-the-floor kick, crisp swung "
        "16th hats, bubbly rubbery FM organ bass hook, chopped R&B vocal ear candy",
    ),
    (
        "diffrent",
        "vibrant 2026 bouncy 4x4 nu-UK garage club energy, tight four-on-the-floor kick, bright "
        "offbeat 909 open hats, cheeky bubbly FM organ bass riff, soulful chopped vocal stabs",
    ),
    (
        "fred again..",
        "emotive late-night UK electronic club texture, intimate pitched vocal chops, "
        "warm analog synth swells, crisp shuffled club percussion",
    ),
    (
        "fred again",
        "emotive late-night UK electronic club texture, intimate pitched vocal chops, "
        "warm analog synth swells, crisp shuffled club percussion",
    ),
    (
        "joy anonymous",
        "euphoric London club garage energy, soulful vocal loops, "
        "warm Rhodes keys, driving 4x4 swung drums",
    ),
    (
        "nia archives",
        "lo-fi analog UK club percussion energy, soulful British female vocals, "
        "warm round sub-bass, dusty sampled percussion",
    ),
    (
        "chris stussy",
        "deep hypnotic Dutch minimal tech house groove, warm rounded analog sub-bass, "
        "crisp shuffled micro-percussion, hazy late-night synth chords",
    ),
    (
        "josh baker",
        "silky 2026 minimal deep tech house swing, punchy 4x4 analog kick, warm elastic walking "
        "SH-101 bassline, crisp 909 rimshots and shakers, dry spoken hook",
    ),
    (
        "beltran",
        "bouncy 2026 minimal tech house club groove, rubbery offbeat bassline bounce, punchy 4x4 "
        "kick, dry funky percussion ear-candy, charismatic deadpan vocal hook",
    ),
    (
        "four tet",
        "intricate organic UK electronic percussion, shimmering harp-like plucks, "
        "warm deep sub-bass, hypnotic evolving polyrhythms",
    ),
    (
        "disclosure",
        "sleek modern 4x4 UK garage and deep house sheen, snappy swung hi-hats, "
        "rubbery analog bassline, lush Rhodes minor-9th stabs, crisp soulful vocals",
    ),
    (
        "overmono",
        "cinematic UK rave 4x4 garage euphoria, haunting pitched vocal phrases, "
        "warm round analog sub-bass, atmospheric club tension",
    ),
    (
        "conducta",
        "bouncy modern 4x4 UKG club swing, tight rimshot ghost notes, "
        "rubbery M1 organ and elastic sub bounce, playful chopped vocal hooks",
    ),
    (
        "oppidan",
        "high-energy modern 4x4 UK garage club bounce, sharp punchy four-on-the-floor drums, "
        "rubbery plucky FM organ bass stabs, tight vocal chops",
    ),
    (
        "skrillex",
        "razor-sharp hyper-clean club drum transients, kinetic 4x4 UK garage percussion bounce, "
        "bold punchy sub-bass drops, inventive chopped vocal hooks",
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
        "sunlit euphoric 4x4 UK garage and French-touch synth warmth, driving swung 4x4 drums, "
        "lush pitched vocal chops, glossy bouncy bassline",
    ),
    (
        "bicep",
        "widescreen euphoric 4x4 UK club energy, glowing analog arpeggios, "
        "deep rolling sub-bass, hypnotic haunting vocal pads",
    ),
    (
        "burial",
        "rain-soaked South London midnight UK garage atmosphere, vinyl crackle, "
        "warm rimshots, cavernous pitched R&B vocal ghosts, deep sub-bass",
    ),
    (
        "notion",
        "high-energy 4x4 Bristol UK garage bounce, punchy rubbery organ bass, "
        "crisp driving club drums, infectious vocal hook chops",
    ),
    (
        "higgo",
        "smooth melodic London 4x4 UK garage swing, warm organ chords, "
        "clean rubbery sub-bass, soulful pitch-shifted female vocal cuts",
    ),
    (
        "mph",
        "sleek futuristic 4x4 UK garage precision, crisp metallic-free 4x4 swung groove, "
        "tight bouncy FM organ bass drops, clean club energy",
    ),
    (
        "ipc",
        "raw 90s vinyl 4x4 UK garage bounce, punchy four-on-the-floor kick, claps on 2 and 4, "
        "warm deep dub sub-bass, sparse Rhodes chords, pitched soulful vocal cuts",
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
        "Wait a minute",
        "Say it again",
        "Don't tell me",
        "Too late now",
        "I can't wait",
        "Leave it there",
    ),
    "speed_garage": (
        "Say it again",
        "Don't test me",
        "Wait a second",
        "Run it back",
        "Too late now",
        "Right here",
    ),
    "bassline": (
        "Watch this",
        "Don't move",
        "Say it again",
        "Too late now",
        "Say less",
        "Right now",
    ),
    "tech_house": (
        "Wait a minute",
        "Can't decide",
        "Too cool now",
        "Say less",
        "Pick it up",
        "Leave it on",
    ),
}

_CLEAN_HUMAN_ADLIBS: dict[str, tuple[str, ...]] = {
    "uk_garage": (
        "(Wait — wait)",
        "(Right there)",
        "(Say it)",
    ),
    "speed_garage": (
        "(Hey — hey)",
        "(Right there)",
        "(Come on)",
    ),
    "bassline": (
        "(Watch — watch)",
        "(Right now)",
        "(Hey)",
    ),
    "tech_house": (
        "(Uh — right there)",
        "(Wait)",
        "(Check it)",
    ),
}


def _sanitize_meta_lyrics(lyrics_with_tags: str, genre_key: str) -> str:
    """Replace meta buzzwords, stage-direction leaks & AI pop cliches preserving [Bracket] tags."""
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
        if (
            _META_LYRIC_BANNED_RE.search(stripped)
            or _CLICHE_LYRIC_BANNED_RE.search(stripped)
            or contains_ai_lyric_cliche_or_stage_leak(stripped)
        ):
            if stripped.startswith("(") and stripped.endswith(")"):
                cleaned_lines.append(adlibs[adlib_idx % len(adlibs)])
                adlib_idx += 1
            else:
                cleaned_lines.append(bank[line_idx % len(bank)])
                line_idx += 1
        else:
            cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def _enforce_club_vocal_sparsity(
    lyrics_with_tags: str,
    genre_key: str,
    *,
    vocal_mode: VocalMode = "build_hook_only",
    seed_salt: str = "",
) -> str:
    """Enforce real-world hit club vocal sparsity & clean instrumental DJ intro/outro."""
    if not lyrics_with_tags or not lyrics_with_tags.strip():
        return lyrics_with_tags
    return enforce_vocal_mode_sparsity(
        lyrics_with_tags,
        genre_key=genre_key,
        vocal_mode=vocal_mode,
        seed_salt=seed_salt,
    )


_GENRE_PRODUCER_TEMPLATES: dict[str, dict[str, str]] = {
    "uk_garage": {
        "caption_base": (
            "Modern 2026 upbeat 4x4 UK garage nu-garage banger, tight punchy four-on-the-floor "
            "kick on every beat, crisp dry clap and rimshot on beats 2 and 4, bright offbeat 909 "
            "open hi-hats and skippy swung 16th shakers, bubbly rubbery FM organ bass and warm "
            "elastic mono sub riff, bright staccato M1 organ and Rhodes stabs, vibrant club mix"
        ),
        "vocal_addition": (
            ", bright dry pitch-shifted UK soulful vocal chops and minimal club hook phrases"
        ),
        "instrumental_addition": ", purely instrumental 4x4 club dub groove with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 8-Bar Punchy 4x4 Kick, Swung 16th Hats, Filtered Organ Stab]\n"
            "\n"
            "[Build - Tight Snare Lift, Pitch-Shifted Vocal Chop Tease, 1-Beat Silence Stop]\n"
            "(Wait a minute, say it again)\n"
            "\n"
            "[Drop 1 - Bouncy 4x4 Nu-UKG Kick, Bubbly FM Organ Bass, Sparse Vocal Chops]\n"
            "Wait a minute, say it again\n"
            "(Right there, right there)\n"
            "\n"
            "[Breakdown - Bright M1 Organ Stabs, Minimal Vocal Hook, Clean Dub Space]\n"
            "Don't tell me wait another second\n"
            "\n"
            "[Drop 2 - Octave-Lifted Elastic Bass Switch-Up, Swung 909 Hats, Chopped Hook]\n"
            "Wait a minute, say it again\n"
            "(Bring it back, right now)\n"
            "\n"
            "[Outro - Pure Instrumental Stripped 4x4 Club Drums, Warm Sub Tail]"
        ),
        "lyrics_instrumental": (
            "[Intro - Punchy 4x4 Kick, Bright Swung 16th Hats, Filtered M1 Organ Pulse]\n"
            "\n"
            "[Groove A - Driving 4x4 Nu-UKG Drums, Crisp Clap on 2 and 4, Bubbly Elastic Sub]\n"
            "\n"
            "[Build - Tight Snare Roll, Filtered Organ Stabs, 1-Beat Silence Cutout]\n"
            "\n"
            "[Drop 1 - Bouncy FM Organ Bass Hook, Tight 4x4 Pocket, Bright Swung Hats]\n"
            "\n"
            "[Breakdown - Crisp Rhodes Minor-9th Stabs, Clean Sub Hum]\n"
            "\n"
            "[Drop 2 - Octave-Jump Bouncy Bass Switch-Up, Driving Shuffled Percussion]\n"
            "\n"
            "[Outro - Stripped 4x4 Club Drums and Clean Sub Tail]"
        ),
    },
    "speed_garage": {
        "caption_base": (
            "Modern 2026 bouncy 4x4 UK speed garage club weapon, relentless four-on-the-floor 909 "
            "kick on every beat, crisp clap on beats 2 and 4, swung offbeat open hi-hats and "
            "triplets, elastic bouncy organ-and-sub bassline riff with clean pitch-bent bounces, "
            "bright classic house organ stabs, punchy vibrant club mix"
        ),
        "vocal_addition": ", bright pitched UK soulful diva vocal chops and tight club hook",
        "instrumental_addition": ", purely instrumental 4x4 dub weapon with no vocals",
        "lyrics_vocal": (
            "[Intro - Instrumental 8-Bar 4x4 Kick, Swung Offbeat Hats, Filtered Organ Stab]\n"
            "\n"
            "[Build - Tight Snare Build, Organ Bass Filter Sweep, 1-Beat Silence Fakeout]\n"
            "(Say it again, run it back)\n"
            "\n"
            "[Drop 1 - Bouncy Elastic Speed Garage Bass, Driving 4x4 Kick, Sparse Vocal Chops]\n"
            "Say it again, run it back\n"
            "(Right here, don't stop)\n"
            "\n"
            "[Breakdown - Bright House Organ Chords, Minimal Vocal Echo, Club Tension]\n"
            "Wait a second, run it back\n"
            "\n"
            "[Drop 2 - Octave-Lifted Bass Switch-Up, Snappy Claps on 2 and 4, Chopped Hook]\n"
            "Say it again, run it back\n"
            "(One more time, right now)\n"
            "\n"
            "[Outro - Pure Instrumental Driving 4x4 Drums and Filtered Sub-Bass]"
        ),
        "lyrics_instrumental": (
            "[Intro - Driving 4x4 Kick, Swung Offbeat Hats, Bright Organ Pulse]\n"
            "\n"
            "[Build - Snare Roll, Sweeping Organ-Bass Filter, 1-Beat Silence Cutout]\n"
            "\n"
            "[Drop 1 - Bouncy Elastic Speed Garage Bassline, Punchy 4x4 Drums]\n"
            "\n"
            "[Breakdown - Filtered House Organ Stabs, Clean Sub Hum]\n"
            "\n"
            "[Drop 2 - Lifted Elastic Bass Switch-Up, Full 4x4 Club Drums]\n"
            "\n"
            "[Outro - Clean 4x4 Drum Pocket and Sub Tail]"
        ),
    },
    "bassline": {
        "caption_base": (
            "Modern 2026 musical 4x4 UK bassline and bass house banger, punchy four-on-the-floor "
            "kick on every beat, crisp clap on beats 2 and 4, swung hi-hats, bouncy modulated FM "
            "organ-donk bass hook with clean negative space and deep mono sub-bass, bright club mix"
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
    vocal_mode: VocalMode = "build_hook_only"
    melodic_density: MelodicDensity = "bass_hook_stabs"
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
            "vocal_mode": self.vocal_mode,
            "melodic_density": self.melodic_density,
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
    # Modern UKG/House club bangers default to minimal build-only vocal hooks unless
    # the user explicitly requested a purely instrumental dubplate.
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
        f"[Build - Rising Snare Tension, Dry Vocal Hook, 1-Bar Cutout]\n{cleaned}\n\n"
        f"[Drop 1 - Full Club Beat, Deep Sub-Bass Groove]\n\n"
        f"[Breakdown - Stripped Percussion, Filtered Tension]\n{cleaned}\n\n"
        f"[Drop 2 - Heavy Bass Switch-Up, Crisp Groove]\n\n"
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
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    seed_salt: str = "",
) -> SongwriterPlan:
    template = _GENRE_PRODUCER_TEMPLATES.get(genre_key, _GENRE_PRODUCER_TEMPLATES["uk_garage"])
    has_explicit_lyrics = bool(explicit_lyrics.strip())
    explicit_inst_requested = _INSTRUMENTAL_CUES_RE.search(creative_prompt or "") is not None
    explicit_vocal_requested = _VOCAL_CUES_RE.search(creative_prompt or "") is not None

    resolved_density: MelodicDensity = resolve_melodic_density(
        explicit_density=melodic_density,
        creative_prompt=creative_prompt,
        target_genre=genre_key,
        seed_salt=seed_salt or creative_prompt[:64],
    )
    density_spec = get_melodic_density_spec(resolved_density)

    if is_remix:
        if has_explicit_lyrics:
            is_instrumental = explicit_lyrics.strip().lower() in ("[instrumental]", "instrumental")
            resolved_vocal: VocalMode = (
                "instrumental_dub" if is_instrumental else "short_vocal_hook"
            )
        elif explicit_inst_requested or (pre_clean_vocals and not explicit_vocal_requested):
            is_instrumental = True
            resolved_vocal = "instrumental_dub"
        else:
            # Keep vocal-aware remix mode without inventing conflicting new sung lyrics
            is_instrumental = False
            resolved_vocal = resolve_vocal_mode(
                explicit_mode=vocal_mode,
                creative_prompt=creative_prompt,
                target_genre=genre_key,
                seed_salt=seed_salt or creative_prompt[:64],
            )
            if resolved_vocal == "instrumental_dub":
                is_instrumental = True
    else:
        resolved_vocal = resolve_vocal_mode(
            explicit_mode=vocal_mode,
            creative_prompt=creative_prompt,
            explicit_lyrics=explicit_lyrics,
            target_genre=genre_key,
            seed_salt=seed_salt or creative_prompt[:64],
        )
        is_instrumental = get_vocal_mode_spec(resolved_vocal).is_instrumental

    vocal_spec = get_vocal_mode_spec(resolved_vocal)

    scrubbed_user = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(creative_prompt))
    base_caption = template["caption_base"]
    if density_spec.strip_melodic_terms:
        scrubbed_user = strip_melodic_chords_from_caption(scrubbed_user)
        base_caption = strip_melodic_chords_from_caption(base_caption)

    # Wave 43 Root-Cause Fix: Eliminate mid-word truncation (`punchy four-,`) and 4x duplicated
    # boilerplate so bassline melody, organ/synth texture, and crisp club mix tags stay intact!
    parts: list[str] = []
    if scrubbed_user:
        parts.append(_trim_caption_cleanly(scrubbed_user, max_chars=155))
    if is_remix and not has_explicit_lyrics and not is_instrumental and not pre_clean_vocals:
        parts.append("re-groove drums and rolling sub-bass tightly around the original vocal hook")
        parts.append(base_caption)
        parts.append(density_spec.caption_directive)
    else:
        parts.append(base_caption)
        parts.append(density_spec.caption_directive)
        parts.append(vocal_spec.caption_directive)

    if cluster_blueprint.strip():
        clean_cluster = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(cluster_blueprint))
        if density_spec.strip_melodic_terms:
            clean_cluster = strip_melodic_chords_from_caption(clean_cluster)
        if clean_cluster:
            parts.append(_trim_caption_cleanly(clean_cluster, max_chars=95))

    if taste_profile is not None and taste_profile.positive_traits:
        from packages.orchestrator.hit_dna import filter_cross_genre_taste_traits

        safe_traits = filter_cross_genre_taste_traits(
            taste_profile.positive_traits,
            target_genre=genre_key,
            melodic_density=resolved_density,
        )
        clean_traits = [_strip_dsp_jargon(t) for t in safe_traits[:2] if _strip_dsp_jargon(t)]
        if clean_traits:
            parts.append(", ".join(clean_traits))

    # Deduplicate near-identical comma clauses (preserves order, kills redundant 4x4 kick repeats)
    dedup_clauses: list[str] = []
    seen_clause_norms: set[str] = set()
    for block in parts:
        for raw_clause in re.split(r"\s*[,;]\s*", block):
            clause = re.sub(r"\s+", " ", raw_clause).strip(" ,.-")
            if not clause or len(clause) < 3:
                continue
            norm = re.sub(r"[^a-z0-9]+", " ", clause.lower()).strip()
            if not norm or norm in seen_clause_norms:
                continue
            # Skip redundant subset clauses (e.g. "4x4 kick" when "tight punchy 4x4 kick" exists)
            if any(norm in prev and len(norm) < len(prev) for prev in seen_clause_norms):
                continue
            seen_clause_norms.add(norm)
            dedup_clauses.append(clause)

    caption = _trim_caption_cleanly(", ".join(dedup_clauses), max_chars=360)
    caption = _trim_caption_cleanly(
        _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(caption)), max_chars=360
    )
    if density_spec.strip_melodic_terms:
        caption = _trim_caption_cleanly(strip_melodic_chords_from_caption(caption), max_chars=360)

    if has_explicit_lyrics and not is_instrumental:
        lyrics = _wrap_explicit_lyrics(explicit_lyrics, genre_key)
    elif is_instrumental or (is_remix and not has_explicit_lyrics):
        lyrics = build_hit_lyrics_template(
            genre_key=genre_key,
            vocal_mode="instrumental_dub",
            melodic_density=resolved_density,
            seed_salt=seed_salt or creative_prompt[:64],
        )
    else:
        lyrics = build_hit_lyrics_template(
            genre_key=genre_key,
            vocal_mode=resolved_vocal,
            melodic_density=resolved_density,
            seed_salt=seed_salt or creative_prompt[:64],
        )

    learned_avoids = (
        ", ".join(taste_profile.negative_avoidances[:4])
        if (taste_profile is not None and taste_profile.negative_avoidances)
        else ""
    )
    negative_prompt = _merge_negative_prompts(
        genre_key,
        density_spec.negative_additions,
        vocal_spec.negative_additions,
        learned_avoids,
    )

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
        vocal_mode=resolved_vocal,
        melodic_density=resolved_density,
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
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    seed_salt: str = "",
    env: Mapping[str, str] | None = None,
    gemini_client: Any | None = None,
) -> SongwriterPlan:
    """Translate a short producer vibe into a model-native `SongwriterPlan`.

    Enforces Hit-Track Structural DNA (minimal build-hook vocal economy + percussive vs
    balanced vs melodic density) and calls Gemini (`gemini-helium`, fallback
    `gemini-3.5-flash-lite`) when `GEMINI_API_KEY` is set and `is_private_unreleased=False`,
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
        vocal_mode=vocal_mode,
        melodic_density=melodic_density,
        seed_salt=seed_salt,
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

    resolved_vocal = fallback_plan.vocal_mode
    resolved_density = fallback_plan.melodic_density
    density_spec = get_melodic_density_spec(resolved_density)
    vocal_spec = get_vocal_mode_spec(resolved_vocal)

    scrubbed_vibe = _strip_dsp_jargon(scrub_artist_names_to_sonic_physics(creative_prompt))
    if density_spec.strip_melodic_terms:
        scrubbed_vibe = strip_melodic_chords_from_caption(scrubbed_vibe)

    from packages.orchestrator.hit_dna import filter_cross_genre_taste_traits

    safe_taste = (
        filter_cross_genre_taste_traits(
            taste_profile.positive_traits,
            target_genre=genre_key,
            melodic_density=resolved_density,
        )
        if (taste_profile is not None and taste_profile.positive_traits)
        else ()
    )
    taste_hints = ", ".join(safe_taste[:4])
    want_instrumental = fallback_plan.is_instrumental
    has_explicit_lyrics = bool(explicit_lyrics.strip())
    example_hook, example_chop = pick_conversational_micro_hook(
        genre_key=genre_key,
        vocal_mode=resolved_vocal,
        seed_salt=seed_salt or creative_prompt[:64],
    )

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
                "drums and rolling sub-bass tightly around the original vocal hook) and set "
                "is_instrumental=false."
            )
        )
    elif want_instrumental:
        lyrics_rule = (
            "The user requested a PURE INSTRUMENTAL DUBPLATE: emit ONLY bracketed section tags "
            "with arrangement notes and ZERO sung or spoken lines, and set is_instrumental=true."
        )
    elif resolved_vocal == "build_hook_only":
        lyrics_rule = (
            "HIT-RECORD BUILD-HOOK-ONLY VOCAL ECONOMY (CRITICAL — DO NOT WRITE FULL LYRICS!):\n"
            "- Keep [Intro - ...], [Drop 1 - ...], and [Outro - ...] 100% INSTRUMENTAL (ZERO "
            "lyric lines inside Intro, Drop 1, or Outro!).\n"
            "- Invent ONE ultra-catchy, conversational, real-human 2-to-5 word club hook phrase "
            f"(vibe reference ONLY, do not copy verbatim: '{example_hook}').\n"
            "- Place that ONE short phrase ONLY on [Build - ...] right before a 1-bar cutout, "
            "repeat it ONCE in [Breakdown - ...], and optionally put one 1-to-3 word chopped "
            f"echo like '{example_chop}' on [Drop 2 - ...]. Total non-bracket lines across the "
            "ENTIRE song MUST be <= 3! NEVER write verses, rhymes, or pop choruses.\n"
            "- ZERO AI lyric cliches ('hold me close', 'room goes dark', 'hands up high', "
            "'feel the heat', 'never stop the motion', 'city lights', 'neon', 'shadows', "
            "'electric', 'heartbeat', 'lose control') and ZERO production/stage words outside "
            "brackets ('minimal rolling groove', 'tightening snare', 'bassline', 'two-step', "
            "'wobble', 'Reese', 'DJ', 'reload'). Set is_instrumental=false."
        )
    elif resolved_vocal == "micro_chops":
        lyrics_rule = (
            "RHYTHMIC VOCAL MICRO-CHOPS ONLY (ZERO FULL SENTENCES OR VERSES):\n"
            "- Keep [Intro - ...], [Drop 1 - ...], and [Outro - ...] 100% INSTRUMENTAL.\n"
            "- Place ONLY tiny 1-to-3 word parenthesized vocal chops (e.g. '(Wait — wait)', "
            "'(Right there)') on [Build - ...], [Breakdown - ...], and [Drop 2 - ...] (max 3 "
            "total lines across the entire song). Treated strictly like percussive ear-candy. "
            "ZERO AI cliches or stage-direction words. Set is_instrumental=false."
        )
    elif resolved_vocal == "deadpan_mantra":
        lyrics_rule = (
            "DEADPAN SPOKEN CLUB MANTRA (MINIMAL TECH HOUSE / UNDERGROUND UK CLUB STYLE):\n"
            "- Keep [Intro - ...], [Drop 1 - ...], and [Outro - ...] 100% INSTRUMENTAL.\n"
            "- Invent ONE charismatic, conversational, bone-dry spoken 2-to-5 word one-liner "
            "(NEVER sung pop melody, NEVER poetic metaphors). Place it ONCE on [Build - ...] "
            "before a 1-bar silence cutout, ONCE on [Breakdown - ...], and ONCE on [Drop 2 - ...]. "
            "Max 3 total lines. ZERO AI cliches or stage words. Set is_instrumental=false."
        )
    else:
        lyrics_rule = (
            "SPARSE SOULFUL CLUB HOOK (NO FULL VERSES — MAX 4-5 SHORT LINES TOTAL):\n"
            "- Keep [Intro - ...] and [Outro - ...] 100% INSTRUMENTAL.\n"
            "- Write ONLY ONE tight, human, overheard-style 4-to-7 word hook phrase on "
            "[Build - ...] and [Breakdown - ...] plus tiny parenthesized echoes on drops "
            "(max 5 total lines across the entire track). ZERO verses, ZERO AI pop cliches "
            "('neon', 'shadows', 'city lights', 'room goes dark', 'feel the heat', "
            "'lose control'), ZERO production/stage words outside brackets. "
            "Set is_instrumental=false."
        )

    density_rule = f"MELODIC DENSITY = {resolved_density.upper()} ({density_spec.label}):\n" + (
        "STRICTLY NON-MELODIC / RAW PERCUSSIVE GROOVE: Do NOT mention Rhodes chords, "
        "piano chords, warm pads, lush chords, arpeggios, or melodic synth leads in "
        "producer_caption OR bracket tags! Drums, swung percussion, mono sub-bass, "
        "negative space, and 1-note rhythmic hits MUST carry 90% of the track."
        if resolved_density == "percussive_raw"
        else (
            "BASS-LED WITH DRY STACCATO STABS: Bassline rhythm carries the hook, punctuated "
            "only by short dry off-beat organ/dub stabs (1-2 chord loop max — NO lush pop "
            "chord progressions or sustained ballad pads)."
            if resolved_density == "bass_hook_stabs"
            else "MELODIC SOUL MODE: Balance warm minor-9th Rhodes / analog Juno chords with "
            "tight swung club drums and deep mono sub-bass (still club-first, never pop ballad)."
        )
    )

    vibe_text = scrubbed_vibe or f"{genre_key.replace('_', ' ')} underground club weapon"
    instruction = (
        "You are an underground UK Garage, Speed Garage, Bassline, and Tech House club producer "
        "whose tracks get 20M-200M streams because of hypnotic groove restraint, minimalist "
        "conversational vocal hooks, and huge 1-bar pre-drop tension payoffs.\n"
        "Return ONLY valid JSON with exact keys: producer_caption, lyrics_with_tags, "
        "is_instrumental, bpm, keyscale, negative_prompt.\n"
        "STRICT RULES:\n"
        "1. producer_caption: 180 to 360 characters of concrete club sound design "
        "(drum transient feel, swing pocket, mono sub + mid-bass texture, negative space, "
        "1-bar pre-drop cutout tension, mix warmth). "
        "NEVER include artist names (translate them into pure sound physics). "
        "NEVER include DSP spec jargon like LUFS, dBTP, Camelot, or Hz cutoffs.\n"
        f"2. {density_rule}\n"
        "3. lyrics_with_tags: Use square-bracket section tags ([Intro - ...], [Build - ...], "
        "[Drop 1 - ...], [Breakdown - ...], [Drop 2 - ...], [Outro - ...]). "
        + lyrics_rule
        + "\n4. negative_prompt: comma-separated exclusions matching melodic_density & vocal_mode "
        "plus anti-cheese (80s brass/sax/disco/pop ballad/static/metallic fizz).\n"
        f"Mode: {'REMIX of existing audio track' if is_remix else 'Create Original track'}\n"
        f"Target genre: {genre_key.replace('_', ' ')}\n"
        f"Target BPM: {resolved_bpm}\n"
        f"Target key: {resolved_key}\n"
        f"Target duration_sec: {round(resolved_duration)}\n"
        f"Vocal Mode: {resolved_vocal} ({vocal_spec.label})\n"
        f"Melodic Density: {resolved_density} ({density_spec.label})\n"
        f"Producer vibe: {vibe_text}\n"
        + (
            f"Explicit user lyrics to incorporate:\n{explicit_lyrics.strip()}\n"
            if has_explicit_lyrics
            else ""
        )
        + (
            f"Reference sound traits: {_strip_dsp_jargon(cluster_blueprint)[:200]}\n"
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
    if density_spec.strip_melodic_terms:
        sanitized_caption = _trim_caption_cleanly(
            strip_melodic_chords_from_caption(sanitized_caption)
        )
    if len(sanitized_caption) < 40:
        sanitized_caption = fallback_plan.producer_caption

    parsed_inst = bool(parsed.get("is_instrumental", want_instrumental))
    if has_explicit_lyrics and not want_instrumental:
        parsed_inst = False
    elif want_instrumental:
        parsed_inst = True
    elif is_remix and not has_explicit_lyrics:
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
        tag_lines = [
            ln.strip()
            for ln in raw_lyrics.splitlines()
            if ln.strip().startswith("[") and ln.strip().endswith("]")
        ]
        final_lyrics = (
            "\n\n".join(tag_lines) if len(tag_lines) >= 2 else fallback_plan.lyrics_with_tags
        )
    elif raw_lyrics and "[" in raw_lyrics:
        if parsed_inst:
            final_lyrics = enforce_vocal_mode_sparsity(
                raw_lyrics,
                genre_key=genre_key,
                vocal_mode="instrumental_dub",
                seed_salt=seed_salt or creative_prompt[:64],
            )
        else:
            final_lyrics = _enforce_club_vocal_sparsity(
                _sanitize_meta_lyrics(raw_lyrics, genre_key),
                genre_key,
                vocal_mode=resolved_vocal,
                seed_salt=seed_salt or creative_prompt[:64],
            )
        if density_spec.strip_melodic_terms:
            # Ensure bracket arrangement tags also do not summon Rhodes chords on raw tracks
            final_lyrics = "\n".join(
                strip_melodic_chords_from_caption(ln)
                if not (ln.strip().startswith("[") and ln.strip().endswith("]"))
                else re.sub(
                    r"\b(?:moody\s+|warm\s+|lush\s+)?(?:rhodes|piano|juno)\s+"
                    r"(?:minor-9th\s+)?(?:chords?|pads?)\b",
                    "Filtered Sub Pulse",
                    ln,
                    flags=re.IGNORECASE,
                )
                for ln in final_lyrics.splitlines()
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
        vocal_mode="instrumental_dub" if parsed_inst else resolved_vocal,
        melodic_density=resolved_density,
        source="gemini_songwriter",
    )
