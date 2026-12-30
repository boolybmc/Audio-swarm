"""Seed-to-Direction Creative Spark Engine (Wave 36).

Seasoned producers rarely know the exact finished record on minute 1 — they often start from a
single lyric line ("Meet me at the afters"), a rough sound mood, or a blank slate, and explore
3 contrasting musical directions before picking a winner to sculpt (`v1 -> v2 -> v3`).

Pure Python (<5 ms CPU, zero external API calls, zero copyright/artist-name leakage).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

SparkArchetype = Literal["peak_club_roller", "anthemic_hook_weapon", "warehouse_dubplate"]


@dataclass(frozen=True)
class SparkDirection:
    """One concrete, contrasting hit-producer blueprint generated from a rough seed."""

    slot: Literal["A", "B", "C"]
    archetype: SparkArchetype
    title: str
    subtitle: str
    target_genre: str
    target_bpm: int
    vocal_mode: str
    melodic_density: str
    engine: str
    lora_adapter_name: str
    creative_prompt: str
    seed_lyric_hook: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "archetype": self.archetype,
            "title": self.title,
            "subtitle": self.subtitle,
            "target_genre": self.target_genre,
            "target_bpm": int(self.target_bpm),
            "vocal_mode": self.vocal_mode,
            "melodic_density": self.melodic_density,
            "engine": self.engine,
            "lora_adapter_name": self.lora_adapter_name,
            "creative_prompt": self.creative_prompt,
            "seed_lyric_hook": self.seed_lyric_hook,
        }


_GENRE_SPARK_BPMS: dict[str, tuple[int, int, int]] = {
    "uk_garage": (134, 135, 132),
    "speed_garage": (136, 135, 134),
    "bassline": (136, 138, 134),
    "tech_house": (128, 129, 127),
}

_DEFAULT_LYRIC_HOOKS: dict[str, str] = {
    "uk_garage": "Don't tell me twice",
    "speed_garage": "Hold tight, run it back",
    "bassline": "Lock the room",
    "tech_house": "Read the room",
}


def _extract_short_hook(seed_text: str, genre: str) -> str:
    """Extract a punchy 2-6 word club hook phrase from rough user text (or clean genre default)."""
    cleaned = re.sub(r"[\r\n]+", " ", str(seed_text or "")).strip()
    if not cleaned:
        return _DEFAULT_LYRIC_HOOKS.get(genre, "Hold tight")
    # Prefer explicit quoted lyric if user wrote e.g. 'dark garage with "meet me late"'
    quoted = re.findall(r'["\']([^"\']{3,48})["\']', cleaned)
    if quoted:
        return str(quoted[0]).strip()
    words = [w for w in cleaned.split() if w]
    # Short 1-6 word seed is likely a lyric/title hook itself
    if 1 <= len(words) <= 6 and not any(
        kw in cleaned.lower()
        for kw in ("bpm", "garage", "house", "bassline", "organ", "909", "sub", "reese", "dark")
    ):
        return " ".join(words)
    return _DEFAULT_LYRIC_HOOKS.get(genre, "Hold tight")


def generate_three_spark_directions(
    seed_input: str = "",
    *,
    target_genre: str = "uk_garage",
    preferred_lora: str = "booly_club_v3",
    positive_traits: tuple[str, ...] | list[str] = (),
) -> tuple[SparkDirection, SparkDirection, SparkDirection]:
    """Generate 3 contrasting veteran-producer directions (A, B, C) from any rough seed or blank.

    - Direction A (`peak_club_roller`): Bass-hook centerpiece, minimal chopped vocals, 1-beat stop.
    - Direction B (`anthemic_hook_weapon`): Organ/chord stabs + dry hook-on-build payoff.
    - Direction C (`warehouse_dubplate`): Pure instrumental deep groove, gritty Drop 2 switch-up.
    """
    genre = str(target_genre or "uk_garage").strip().lower()
    if genre not in _GENRE_SPARK_BPMS:
        genre = "uk_garage"
    bpm_a, bpm_b, bpm_c = _GENRE_SPARK_BPMS[genre]
    seed_clean = re.sub(r"\s+", " ", str(seed_input or "")).strip()
    hook_phrase = _extract_short_hook(seed_clean, genre)
    lora = str(preferred_lora or "booly_club_v3").strip()

    trait_hint = ""
    clean_traits = [str(t).strip() for t in positive_traits if str(t).strip()][:3]
    if clean_traits:
        trait_hint = f" Lean into signature traits: {', '.join(clean_traits)}."

    mood_clause = (
        f" Inspired by rough seed: {seed_clean[:120]}."
        if seed_clean and seed_clean.lower() != hook_phrase.lower()
        else ""
    )

    dir_a = SparkDirection(
        slot="A",
        archetype="peak_club_roller",
        title="Peak-Time 4x4 Club Roller",
        subtitle=f"{bpm_a} BPM · Locked 4x4 Kick · Bubbly Bass & Sparse Chops",
        target_genre=genre,
        target_bpm=bpm_a,
        vocal_mode="minimal_chops",
        melodic_density="bass_hook_stabs",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook=hook_phrase,
        creative_prompt=(
            f"Upbeat 2026 peak-time 4x4 {genre.replace('_', ' ')} club roller at {bpm_a} BPM "
            "with a tight punchy four-on-the-floor kick on every beat, crisp clap on 2 and 4, "
            "cheeky bubbly FM organ and elastic sub-bass riff as the centerpiece hook, bright "
            f"swung 909 hats, sparse pitched vocal chops teasing '{hook_phrase}', 1-beat dead-stop "
            "fakeout before Drop 1 and Drop 2, warm vibrant club mix (zero dubstep wobble, zero "
            f"broken 2-step).{mood_clause}{trait_hint}"
        ),
    )

    dir_b = SparkDirection(
        slot="B",
        archetype="anthemic_hook_weapon",
        title="Anthemic Organ & Hook Weapon",
        subtitle=f"{bpm_b} BPM · 4x4 Bounce · M1 Organ Stabs & Dry '{hook_phrase}' Hook",
        target_genre=genre,
        target_bpm=bpm_b,
        vocal_mode="hook_on_build",
        melodic_density="melodic_chords",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook=hook_phrase,
        creative_prompt=(
            f"Vibrant 2026 4x4 {genre.replace('_', ' ')} festival weapon at {bpm_b} BPM with a "
            "driving four-on-the-floor kick, snappy claps on 2 and 4, bright percussive Korg M1 "
            f"organ stabs and bouncy warm sub-bass melody, dry spoken build hook '{hook_phrase}' "
            "sitting right in a 1-beat silence drop-stop, clean percussive spinback breakdown, "
            "octave-lifted Drop 2 bassline switch-up, crisp modern London club punch (zero dubstep "
            f"or broken 2-step).{mood_clause}{trait_hint}"
        ),
    )

    dir_c = SparkDirection(
        slot="C",
        archetype="warehouse_dubplate",
        title="Peak-Time Club Dubplate (Pure Groove)",
        subtitle=f"{bpm_c} BPM · Pure Instrumental 4x4 · Swung 909s & Elastic Sub",
        target_genre=genre,
        target_bpm=bpm_c,
        vocal_mode="instrumental_dub",
        melodic_density="percussive_raw",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook="",
        creative_prompt=(
            f"Modern 2026 4x4 {genre.replace('_', ' ')} pure instrumental club dubplate at "
            f"{bpm_c} BPM, locked punchy four-on-the-floor kick on every beat, crisp claps on "
            "beats 2 and 4, hypnotic swung 16th 909 hi-hats, bouncy mono-locked analog rubber "
            "sub-bass groove, subtle stereo dub chord throws, clean percussive breakdown, and "
            "an octave-lifted Drop 2 bass switch-up — zero vocals, zero dubstep wobble, pure 1 AM "
            f"DJ weapon.{mood_clause}{trait_hint}"
        ),
    )

    return (dir_a, dir_b, dir_c)
