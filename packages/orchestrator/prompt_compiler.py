"""Universal Taste-Conditioned 3-Block SCAPs Prompt Compiler.

Upgrades ANY user prompt (even empty or 3 words) into a concise (`<= 1800` char)
3-block SCAPs blueprint (`[GLOBAL_METADATA]`, `[VOCAL_DETAILS]`,
`[SECTION_ARRANGEMENT_EVOLUTION]`) enriched with:
- Weighted Sound Cluster DNA / Blueprint (when active)
- Quantitative Learned Producer Taste traits & Kill avoidance guardrails
- Per-genre club physics targets (BPM, Camelot/musical key, swing, mono <120 Hz sub)
- Safe auto-applied defaults (never requesting uncached LoRAs or overriding explicit flags)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from packages.contracts import DSPAnalysisReport
from packages.orchestrator.cluster_analyzer import format_scaps_blueprint
from packages.orchestrator.hit_dna import (
    MelodicDensity,
    VocalMode,
    filter_cross_genre_taste_traits,
    get_melodic_density_spec,
    get_vocal_mode_spec,
    resolve_melodic_density,
    resolve_vocal_mode,
    strip_melodic_chords_from_caption,
)
from packages.orchestrator.hit_producer_brain import (
    ArrangementStyle,
    compose_hit_producer_blueprint,
)
from packages.orchestrator.taste_learner import LearnedProducerProfile
from packages.orchestrator.taste_memory import (
    ProducerTasteProfile,
    load_producer_taste_profile,
)

MAX_COMPILED_SCAPS_CHARS = 1800

CAMELOT_TO_MUSICAL: dict[str, str] = {
    "1A": "Ab minor",
    "1B": "B major",
    "2A": "Eb minor",
    "2B": "Gb major",
    "3A": "Bb minor",
    "3B": "Db major",
    "4A": "F minor",
    "4B": "Ab major",
    "5A": "C minor",
    "5B": "Eb major",
    "6A": "G minor",
    "6B": "Bb major",
    "7A": "D minor",
    "7B": "F major",
    "8A": "A minor",
    "8B": "C major",
    "9A": "E minor",
    "9B": "G major",
    "10A": "B minor",
    "10B": "D major",
    "11A": "F# minor",
    "11B": "A major",
    "12A": "Db minor",
    "12B": "E major",
}

_GENRE_STYLE_HINTS: dict[str, str] = {
    "uk_garage": (
        "modern 2026 4x4 nu-UK garage club bounce, punchy four-on-the-floor kick, crisp claps "
        "on 2 and 4, swung offbeat 16th hi-hats, bubbly rubbery organ and warm elastic sub-bass, "
        "playful bright UK club energy"
    ),
    "speed_garage": (
        "modern bouncy 4x4 UK speed garage club weapon, tight four-on-the-floor kick with swung "
        "offbeat hi-hats and snappy claps, bouncy warm M1 organ and elastic warped bassline bounce"
    ),
    "bassline": (
        "modern musical 4x4 UK bassline and bass house club roller, punchy four-on-the-floor "
        "kick, bouncy rhythmic FM bass hook with clean negative space, razor swung hi-hats"
    ),
    "tech_house": (
        "modern rolling minimal tech house club groove, tight 4x4 kick and rubbery sub-bass lock, "
        "crisp swung 909 hats, dry percussive ear-candy, sleek dancefloor bounce"
    ),
}


def camelot_to_musical_key(code: str) -> str:
    """Convert a Camelot wheel code (e.g. `4A`, `8B`) into standard musical key notation."""
    cleaned = (code or "").strip().upper()
    return CAMELOT_TO_MUSICAL.get(cleaned, "A minor")


@dataclass(frozen=True)
class CompiledPromptResult:
    """Compiled 3-block SCAPs caption, resolved club targets, and auto-applied taste overrides."""

    scaps_prompt: str
    resolved_bpm: float
    resolved_key_camelot: str
    resolved_key_musical: str
    resolved_swing_pct: float
    resolved_lyrics: str
    is_instrumental: bool
    negative_avoidances: tuple[str, ...] = ()
    negative_prompt: str = ""
    guidance_method: str = "apg"
    taste_overrides_applied: dict[str, Any] = field(default_factory=dict)
    taste_confidence_stage: str = "cold_start"
    vocal_mode: VocalMode = "build_hook_only"
    melodic_density: MelodicDensity = "bass_hook_stabs"
    arrangement_style: ArrangementStyle = "hook_tease_club"
    centerpiece_hook: str = ""

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "resolved_bpm": round(float(self.resolved_bpm), 2),
            "resolved_key_camelot": self.resolved_key_camelot,
            "resolved_key_musical": self.resolved_key_musical,
            "resolved_swing_pct": round(float(self.resolved_swing_pct), 2),
            "is_instrumental": bool(self.is_instrumental),
            "vocal_mode": self.vocal_mode,
            "melodic_density": self.melodic_density,
            "arrangement_style": self.arrangement_style,
            "centerpiece_hook": self.centerpiece_hook,
            "negative_avoidances": list(self.negative_avoidances),
            "negative_prompt": self.negative_prompt,
            "guidance_method": self.guidance_method,
            "taste_overrides_applied": dict(self.taste_overrides_applied),
            "taste_confidence_stage": self.taste_confidence_stage,
            "scaps_char_len": len(self.scaps_prompt),
        }


def _strip_scaps_headers(raw: str) -> str:
    cleaned = raw
    for header in (
        "[GLOBAL_METADATA]",
        "[VOCAL_DETAILS]",
        "[SECTION_ARRANGEMENT_EVOLUTION]",
    ):
        cleaned = cleaned.replace(header, " ")
    return " ".join(cleaned.split()).strip()


def compile_taste_scaps_prompt(
    *,
    target_genre: str = "uk_garage",
    creative_prompt: str = "",
    source_dsp: DSPAnalysisReport | None = None,
    cluster_dna: Mapping[str, Any] | None = None,
    cluster_blueprint: str = "",
    learned_profile: LearnedProducerProfile | None = None,
    base_profile: ProducerTasteProfile | None = None,
    crate_dna: Mapping[str, Any] | None = None,
    auto_apply_taste: bool = True,
    explicit_remix_strength: float | None = None,
    explicit_pre_clean_vocals: bool | None = None,
    explicit_stemfx_transfer: bool | None = None,
    explicit_lora_adapter: str = "",
    available_loras: Sequence[str] = (),
    lyrics: str = "",
    vocal_mode: str | None = None,
    melodic_density: str | None = None,
    explicit_target_bpm: float | None = None,
    arrangement_style: str | None = None,
    attempt_index: int = 0,
) -> CompiledPromptResult:
    """Compile a universal 3-block SCAPs prompt & safe taste-driven parameter recommendations."""
    genre_key = (target_genre or "uk_garage").strip().lower()
    resolved_base = base_profile if base_profile is not None else load_producer_taste_profile()
    bpm_win = resolved_base.bpm_window_for(genre_key)
    genre_priors = learned_profile.for_genre(genre_key) if learned_profile is not None else None
    confidence_stage = (
        learned_profile.confidence_stage if learned_profile is not None else "cold_start"
    )
    crate_genre_map: Mapping[str, Any] | None = None
    if isinstance(crate_dna, Mapping):
        if isinstance(crate_dna.get("genres"), Mapping):
            raw_g = crate_dna["genres"].get(genre_key)
            if isinstance(raw_g, Mapping):
                crate_genre_map = raw_g
        elif crate_dna.get("target_bpm") or crate_dna.get("target_swing_pct"):
            crate_genre_map = crate_dna

    # 1. Resolve BPM / Key / Swing: Explicit -> Cluster -> Source DSP -> Learned -> Crate -> YAML
    resolved_bpm = float(bpm_win.sweet_spot_bpm)
    if crate_genre_map is not None and crate_genre_map.get("target_bpm"):
        resolved_bpm = float(crate_genre_map["target_bpm"])
    if genre_priors is not None and genre_priors.target_bpm is not None:
        resolved_bpm = float(genre_priors.target_bpm)
    if source_dsp is not None and float(source_dsp.bpm) > 0.0:
        resolved_bpm = float(source_dsp.bpm)
    if cluster_dna is not None and cluster_dna.get("target_bpm"):
        resolved_bpm = float(cluster_dna["target_bpm"])
    if explicit_target_bpm is not None and 60.0 <= float(explicit_target_bpm) <= 200.0:
        resolved_bpm = float(explicit_target_bpm)
    resolved_bpm = round(max(60.0, min(200.0, resolved_bpm)), 2)

    resolved_camelot = "8A"
    resolved_musical = "A minor"
    if source_dsp is not None and source_dsp.key_camelot:
        resolved_camelot = str(source_dsp.key_camelot).strip().upper()
        resolved_musical = (
            str(source_dsp.key_musical).strip()
            if getattr(source_dsp, "key_musical", "")
            else camelot_to_musical_key(resolved_camelot)
        )
    if cluster_dna is not None and cluster_dna.get("target_key_camelot"):
        resolved_camelot = str(cluster_dna["target_key_camelot"]).strip().upper()
        resolved_musical = str(
            cluster_dna.get("target_key_musical") or ""
        ).strip() or camelot_to_musical_key(resolved_camelot)

    resolved_swing = float(bpm_win.target_swing_pct)
    if crate_genre_map is not None and crate_genre_map.get("target_swing_pct"):
        resolved_swing = float(crate_genre_map["target_swing_pct"])
    if genre_priors is not None and genre_priors.target_swing_pct is not None:
        resolved_swing = float(genre_priors.target_swing_pct)
    if source_dsp is not None:
        resolved_swing = float(source_dsp.swing_ratio_pct)
    if cluster_dna is not None and cluster_dna.get("target_swing_ratio"):
        resolved_swing = float(cluster_dna["target_swing_ratio"])
    resolved_swing = round(max(45.0, min(75.0, resolved_swing)), 2)

    # 2. Compute safe auto-applied taste overrides (never overriding explicit user choices)
    overrides: dict[str, Any] = {}
    has_enough_signal = learned_profile is not None and (
        learned_profile.total_ratings >= 2
        or (genre_priors is not None and genre_priors.kept_count >= 2)
    )
    if auto_apply_taste and learned_profile is not None and has_enough_signal:
        if (
            explicit_remix_strength is None
            and genre_priors is not None
            and genre_priors.optimal_remix_strength is not None
        ):
            overrides["remix_strength"] = round(float(genre_priors.optimal_remix_strength), 3)

        avoid_lower = {a.lower() for a in learned_profile.negative_avoidances}
        wants_pre_clean = (
            genre_priors is not None and genre_priors.recommended_pre_clean_vocals
        ) or "vocal bleed" in avoid_lower
        if explicit_pre_clean_vocals is None and wants_pre_clean:
            overrides["pre_clean_vocals"] = True

        if (
            explicit_stemfx_transfer is None
            and genre_priors is not None
            and genre_priors.recommended_stemfx_transfer
        ):
            overrides["stemfx_transfer"] = True

        available_set = {str(name).strip() for name in available_loras if str(name).strip()}
        if (
            not explicit_lora_adapter.strip()
            and genre_priors is not None
            and genre_priors.preferred_lora
            and genre_priors.preferred_lora in available_set
        ):
            overrides["lora_adapter_name"] = genre_priors.preferred_lora

    # 3. Assemble 3-block SCAPs caption conditioned on Melodic Density & Vocal Mode
    user_clean = " ".join((creative_prompt or "").split()).strip()
    resolved_density = resolve_melodic_density(
        explicit_density=melodic_density,
        creative_prompt=user_clean,
        target_genre=genre_key,
    )
    density_spec = get_melodic_density_spec(resolved_density)

    clean_lyrics = (lyrics or "").strip()
    prompt_lower = user_clean.lower()
    explicitly_instrumental = any(
        cue in prompt_lower
        for cue in ("instrumental", "no vocal", "without vocal", "dub mix", "beats only")
    )
    explicitly_vocal = (not explicitly_instrumental) and any(
        cue in prompt_lower
        for cue in (
            "vocal",
            "chopped vocal",
            "acapella",
            "singing",
            "singer",
            "chorus",
            "female voice",
            "male voice",
            "r&b hook",
        )
    )
    resolved_vocal = resolve_vocal_mode(
        explicit_mode=vocal_mode,
        creative_prompt=user_clean,
        explicit_lyrics=clean_lyrics,
        target_genre=genre_key,
    )
    vocal_spec = get_vocal_mode_spec(resolved_vocal)

    genre_label = genre_key.replace("_", " ")
    genre_hint = _GENRE_STYLE_HINTS.get(
        genre_key,
        f"{genre_label} club production with tight mono sub-bass and crisp transients",
    )

    hit_blueprint = compose_hit_producer_blueprint(
        target_genre=genre_key,
        resolved_bpm=resolved_bpm,
        melodic_density=resolved_density,
        vocal_mode=resolved_vocal,
        creative_prompt=user_clean,
        explicit_arrangement_style=arrangement_style,
        attempt_index=attempt_index,
        seed_salt=f"{resolved_bpm}:{resolved_camelot}:{user_clean[:40]}",
    )

    global_parts: list[str] = []
    if user_clean:
        user_body = _strip_scaps_headers(user_clean)[:360]
        if density_spec.strip_melodic_terms:
            user_body = strip_melodic_chords_from_caption(user_body) or user_body
        global_parts.append(user_body)
    global_parts.append(
        f"{genre_label} ({genre_hint}); {resolved_bpm:.1f} BPM, {resolved_musical} "
        f"({resolved_camelot}), {resolved_swing:.1f}% swing, strict mono sub <120 Hz, "
        f"club transient punch; {density_spec.caption_directive}"
    )
    if cluster_blueprint.strip():
        cb_body = _strip_scaps_headers(cluster_blueprint)[:240]
        if density_spec.strip_melodic_terms:
            cb_body = strip_melodic_chords_from_caption(cb_body) or cb_body
        global_parts.append(f"Cluster Blueprint: {cb_body}")
    global_parts.append(hit_blueprint.to_global_fragment())

    positive_traits = (
        filter_cross_genre_taste_traits(
            learned_profile.positive_traits,
            target_genre=genre_key,
            melodic_density=resolved_density,
        )[:5]
        if (auto_apply_taste and learned_profile is not None)
        else ()
    )
    if positive_traits:
        global_parts.append("Prioritize: " + ", ".join(positive_traits))

    from packages.orchestrator.songwriter_planner import GENRE_ANTI_CHEESE_NEGATIVES

    anti_cheese_tokens = [
        tok.strip().lower()
        for tok in GENRE_ANTI_CHEESE_NEGATIVES.get(
            genre_key, GENRE_ANTI_CHEESE_NEGATIVES["uk_garage"]
        ).split(",")
        if tok.strip()
    ]
    density_neg_tokens = [
        tok.strip().lower() for tok in density_spec.negative_additions.split(",") if tok.strip()
    ]
    vocal_neg_tokens = [
        tok.strip().lower() for tok in vocal_spec.negative_additions.split(",") if tok.strip()
    ]
    base_avoids = [
        "vocal bleed",
        "metallic artifacts",
        "muddy sub",
        "harsh 6khz crackle",
        "dull low-pass wash",
    ]
    learned_avoids = (
        list(learned_profile.negative_avoidances[:5])
        if (auto_apply_taste and learned_profile is not None)
        else []
    )
    merged_avoids: list[str] = []
    for item in (
        *anti_cheese_tokens[:6],
        *density_neg_tokens,
        *vocal_neg_tokens[:4],
        *hit_blueprint.negative_additions,
        *learned_avoids,
        *base_avoids,
        *anti_cheese_tokens[6:],
        *vocal_neg_tokens[4:],
    ):
        low = item.strip().lower()
        if low and low not in merged_avoids:
            merged_avoids.append(low)
    avoid_tuple = tuple(merged_avoids[:48])
    # Route Kill avoidances, psychoacoustic ear-fatigue guards & anti-cheese to Negative CFG
    negative_prompt = ", ".join(avoid_tuple)

    if vocal_mode is not None and vocal_mode.strip().lower() != "auto":
        is_instrumental = vocal_spec.is_instrumental
    else:
        is_instrumental = (not bool(clean_lyrics)) and (
            vocal_spec.is_instrumental or (not explicitly_vocal)
        )
    resolved_lyrics = (
        clean_lyrics if clean_lyrics else ("[Instrumental]" if is_instrumental else "")
    )
    if is_instrumental and resolved_vocal == "instrumental_dub":
        vocal_block = vocal_spec.vocal_block_directive
    elif is_instrumental:
        vocal_block = (
            "Instrumental or tight rhythmic vocal chops carved cleanly above 220 Hz; "
            "dry foreground studio presence locked tightly to the groove."
        )
    else:
        vocal_block = vocal_spec.vocal_block_directive

    arrangement_block = hit_blueprint.arrangement_arc

    global_text = ". ".join(part.rstrip(".") for part in global_parts if part.strip()) + "."
    compiled = format_scaps_blueprint(
        global_metadata=global_text,
        vocal_details=vocal_block,
        section_arrangement_evolution=arrangement_block,
    )
    if len(compiled) > MAX_COMPILED_SCAPS_CHARS:
        # Trim only global_text so all 3 SCAPs section headers remain intact
        overhead = len(compiled) - len(global_text)
        allowed_global = max(120, MAX_COMPILED_SCAPS_CHARS - overhead - 4)
        compiled = format_scaps_blueprint(
            global_metadata=global_text[:allowed_global].rstrip(" .,;") + ".",
            vocal_details=vocal_block,
            section_arrangement_evolution=arrangement_block,
        )

    return CompiledPromptResult(
        scaps_prompt=compiled,
        resolved_bpm=resolved_bpm,
        resolved_key_camelot=resolved_camelot,
        resolved_key_musical=resolved_musical,
        resolved_swing_pct=resolved_swing,
        resolved_lyrics=resolved_lyrics,
        is_instrumental=is_instrumental,
        negative_avoidances=avoid_tuple,
        negative_prompt=negative_prompt,
        guidance_method="apg",
        taste_overrides_applied=overrides,
        taste_confidence_stage=confidence_stage,
        vocal_mode=resolved_vocal,
        melodic_density=resolved_density,
        arrangement_style=hit_blueprint.arrangement_style,
        centerpiece_hook=hit_blueprint.centerpiece_hook,
    )
