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
        title="Peak-Time Club Roller",
        subtitle=f"{bpm_a} BPM · Elastic Bass Centerpiece · Sparse Vocal Chops",
        target_genre=genre,
        target_bpm=bpm_a,
        vocal_mode="minimal_chops",
        melodic_density="bass_hook_stabs",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook=hook_phrase,
        creative_prompt=(
            f"Peak-time {genre.replace('_', ' ')} club roller at {bpm_a} BPM with a cheeky elastic "
            "sub-bass riff as the unforgettable centerpiece hook, crisp swung 909 hats and ghost "
            f"rimshots, sparse pitched vocal chops teasing '{hook_phrase}', bold negative space "
            "with a 1-beat dead-stop fakeout before Drop 1 and Drop 2, warm non-fatiguing analog "
            f"midrange, zero cheesy pop verses.{mood_clause}{trait_hint}"
        ),
    )

    dir_b = SparkDirection(
        slot="B",
        archetype="anthemic_hook_weapon",
        title="Anthemic Organ & Hook Weapon",
        subtitle=f"{bpm_b} BPM · M1 Organ Stabs · Dry '{hook_phrase}' Build Hook",
        target_genre=genre,
        target_bpm=bpm_b,
        vocal_mode="hook_on_build",
        melodic_density="melodic_chords",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook=hook_phrase,
        creative_prompt=(
            f"High-impact {genre.replace('_', ' ')} festival weapon at {bpm_b} BPM anchored by "
            "vintage percussive M1 organ stabs and a bouncy warm sub-bass melody, bone-dry spoken "
            f"build hook '{hook_phrase}' sitting right in a 1-beat silence drop-stop, dark "
            "percussive spinback breakdown, explosive Drop 2 bassline switch-up, warm Neve chest "
            f"punch.{mood_clause}{trait_hint}"
        ),
    )

    dir_c = SparkDirection(
        slot="C",
        archetype="warehouse_dubplate",
        title="Warehouse Dubplate (Pure Groove)",
        subtitle=f"{bpm_c} BPM · Pure Instrumental · Swung 909s & Gritty Drop 2",
        target_genre=genre,
        target_bpm=bpm_c,
        vocal_mode="instrumental_dub",
        melodic_density="percussive_raw",
        engine="ace_step_15_xl_sft",
        lora_adapter_name=lora,
        seed_lyric_hook="",
        creative_prompt=(
            f"Underground late-night {genre.replace('_', ' ')} pure instrumental dubplate at "
            f"{bpm_c} BPM, hypnotic swung 909 hi-hats and snappy claps, heavy mono-locked analog "
            "rubber sub-bass groove, subtle 3D stereo dub chord throws, raw percussive breakdown, "
            f"and a dirtier Drop 2 bass switch-up — zero vocals, pure 1 AM DJ weapon."
            f"{mood_clause}{trait_hint}"
        ),
    )

    return (dir_a, dir_b, dir_c)
