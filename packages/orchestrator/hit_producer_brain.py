"""Seasoned Hit-Producer Brain, Psychoacoustic Song Psychology & Rule-Breaking Arrangement Engine.

Encodes the concrete production craft that separates chart-topping, pro-DJ-played club records
from technically clean but forgettable AI loops:
1. Unforgettable Musical Centerpiece ("The Crowd Moment") — one unmistakable hook/motif that
   listeners remember 10 seconds after the drop (never generic background filler).
2. Tension, Breath & Physical Payoff — 1-2 beat pre-drop silence/cutouts, negative space between
   kick and bass, and genuine Drop 2 evolution so people *feel* the track physically.
3. 4-Bar Human Ear-Candy — micro-variations every 4-8 bars (ghost snare fills, open-hat lifts,
   delayed dub vocal throws, bass filter turnarounds) so no two bars feel copy-pasted.
4. Psychoacoustic Ear-Pleasure Direction — warm analog 100-200 Hz chest punch, clean 300 Hz mud
   carve, silky non-fatiguing 2.5-5 kHz presence (zero plastic digital glare), and 3D stereo depth.
5. Non-Textbook Arrangement Modes — breaks sterile "16-bar beat-only intro -> 16-bar outro" rules
   when a magnetic 4-8 bar hook-tease or cold-drop anthem opening hits harder on real dancefloors.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

ArrangementStyle = Literal["hook_tease_club", "cold_drop_anthem", "hypnotic_roller"]

VALID_ARRANGEMENT_STYLES: tuple[ArrangementStyle, ...] = (
    "hook_tease_club",
    "cold_drop_anthem",
    "hypnotic_roller",
)

# Psychoacoustic ear-pleasure & anti-AI / anti-dubstep negative tokens for APG Negative CFG
HIT_PRODUCER_NEGATIVES: tuple[str, ...] = (
    "generic stock loop",
    "monotonous unchanged bars",
    "harsh 3khz to 5khz digital glare",
    "brittle plastic synths",
    "grating squelchy acid buzzsaw",
    "monotone 1-note distorted siren bass",
    "dubstep",
    "brostep",
    "riddim",
    "half-time dubstep snare",
    "harsh screeching dubstep growl",
    "broken 2-step beat",
    "thin hollow mid-bass",
    "lifeless robotic drum machine",
    "flat 2d mono wash",
    "cheesy festival edm hands-up build",
    "sterile copy-paste 16-bar intro",
)


@dataclass(frozen=True)
class HitProducerBlueprint:
    """Concrete seasoned-producer creative & structural blueprint injected into SCAPs."""

    genre_key: str
    arrangement_style: ArrangementStyle
    centerpiece_hook: str
    ear_candy_directive: str
    psychoacoustic_tone: str
    arrangement_arc: str
    intro_section_tag: str
    build_section_tag: str
    drop1_section_tag: str
    breakdown_section_tag: str
    drop2_section_tag: str
    outro_section_tag: str
    negative_additions: tuple[str, ...] = HIT_PRODUCER_NEGATIVES

    def to_global_fragment(self) -> str:
        """Compact, high-signal producer direction for SCAPs [GLOBAL_METADATA]."""
        return (
            f"Signature Hook Centerpiece: {self.centerpiece_hook}. "
            f"Human Ear-Candy: {self.ear_candy_directive}. "
            f"Ear-Pleasure Tone: {self.psychoacoustic_tone}"
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "genre_key": self.genre_key,
            "arrangement_style": self.arrangement_style,
            "centerpiece_hook": self.centerpiece_hook,
            "ear_candy_directive": self.ear_candy_directive,
            "psychoacoustic_tone": self.psychoacoustic_tone,
            "arrangement_arc": self.arrangement_arc,
        }


_CENTERPIECES_BY_GENRE: dict[str, tuple[str, ...]] = {
    "uk_garage": (
        "infectious bouncy 4x4 nu-UK garage M1 organ bass hook playing cheeky call-and-response "
        "with a tight four-on-the-floor punchy kick, crisp swung offbeat 909 hats, bright clap "
        "on 2 and 4, and a soulful chopped R&B vocal phrase hitting a 1-beat dead-stop before drop",
        "uplifting modern 4x4 London club groove with a bubbly rubbery FM bassline melody dancing "
        "in clean negative space over a driving four-on-the-floor kick, crisp shuffled 16th hats, "
        "glossy chopped vocal stabs, and warm stereo-delayed Rhodes chord answers every 4th bar",
        "cheeky syncopated modern UKG organ-and-pluck hook over a rock-solid 4x4 club kick and "
        "swung shaker pocket, playful elastic sub-bass slides with zero dubstep distortion, and "
        "an energetic octave-bounce bassline lift on Drop 2",
    ),
    "tech_house": (
        "swaggering rubber-elastic offbeat sub-bass riff surrounded by bold negative space, "
        "dusty late-swung 909 hi-hats, a cheeky bone-dry spoken attitude hook, and subtle "
        "filtered brass/acid ear-candy stabs punctuating every 4th bar",
        "hypnotic rolling bassline groove with unmistakable rhythmic bounce, warm analog "
        "percussive woodblocks and conga taps, sparse pitched vocal cuts, and dramatic 2-beat "
        "kick-drop tension stops that make the room erupt on the downbeat",
        "infectious funky jackin' bass hook locking tightly against a chest-thumping analog kick, "
        "velvety muted Juno chord whispers with stereo dub delay, and evolving crisp hat "
        "micro-grooves that open wider on Drop 2",
        "silky 2026 minimal deep-tech rolling sub-bass pocket locked to a hypnotic swung 909 "
        "kick-and-shaker groove, ghost-tom 4-bar turnarounds, dusty stereo-side dub stab "
        "whispers, and a bone-dry deadpan 2-to-4 word build refrain with zero cheesy pads",
    ),
    "house_warm": (
        "warm analog Juno-60 chord stabs with subtle tape dub delay floating over an infectious "
        "rolling funky bassline, live swung shakers and conga micro-grooves, and a haunting "
        "breathy vocal chop hook teasing from bar 1",
        "classic soulful-yet-underground Amsterdam/London club bass groove with lush warm "
        "120 Hz analog kick punch, crisp open-hat lift on every 8th bar, and an unforgettable "
        "filtered Rhodes/organ hook that breathes in and out of negative space",
    ),
    "speed_garage": (
        "bouncy musical modern 4x4 UK speed garage organ-and-sub bassline playing an infectious "
        "syncopated 4-bar club melody, crisp swung offbeat hi-hats, bright soulful chopped vocal "
        "stab with dub-delay throw, and a punchy four-on-the-floor club kick (zero dubstep wobble)",
        "high-energy modern 4x4 speed garage rubber bassline melody bouncing cleanly between warm "
        "round sub weight and punchy analog mid-bass stabs, driven by a locked four-on-the-floor "
        "kick, snappy 909 claps on 2 and 4, and a razor-sharp 1-beat pre-drop silence stop",
    ),
    "bassline": (
        "catchy rhythmic musical 4x4 UK bassline hook with bouncy pitch-bent sub slides and warm "
        "analog organ stabs over punchy chest-thumping 4x4 kicks, cheeky 1-beat snare-and-vocal "
        "fakeout stops, and a deeper groovy Drop 2 bassline melody switch-up",
        "infectious club 4x4 sub-bass hook with tight negative-space pauses between bouncy "
        "notes (so every bass groove slams cleanly without dubstep screeching), razor swung 909 "
        "hats, and hypnotic stripped percussive breakdown tension",
    ),
}

_EAR_CANDY_BY_GENRE: dict[str, tuple[str, ...]] = {
    "uk_garage": (
        "micro-variations every 4 bars: subtle rimshot ghost notes, open-hat decay lifts on bar 8, "
        "pitched vocal delay throw on turnarounds, and a crisp 1-beat drum cutout before Drop 2",
        "human off-grid hat swing, reverse cymbal breath swells into phrase changes, live snare "
        "flam fills on bar 16, and subtle bass glide variations so no two 4-bar phrases repeat",
    ),
    "tech_house": (
        "human 4-bar ear-candy: muted cowbell/conga offbeat accents, subtle filtered noise breath "
        "before bar 9, tight clap flam turnarounds, and a cheeky 2-beat kick drop-out fakeout",
        "micro-evolving groove every 4 bars: hi-hat velocity accents, short dubbed-out vocal echo "
        "throws into stereo width, bass filter openings on bar 8, and extra shaker lift on Drop 2",
    ),
    "speed_garage": (
        "warehouse ear-candy every 4 bars: chopped rave vocal echo tails, snappy breakbeat fill "
        "rolls on bar 8, sub-bass filter dive into a 1-beat silence fakeout, and heavier Drop 2",
    ),
    "bassline": (
        "surgical 4-bar club ear-candy: tight drum fill turnarounds, pitch-bent bass answer notes "
        "on bar 8, crisp 1-beat pre-drop silence breath, and nasty modulated Drop 2 switch-up",
    ),
}

_PSYCHOACOUSTIC_TONE_DIRECTIVES: dict[str, str] = {
    "uk_garage": (
        "warm analog Neve-style 100-180 Hz chest punch, rock-solid mono sub <120 Hz, clean carved "
        "300 Hz low-mids, silky non-fatiguing 2.5-5 kHz presence with zero harsh digital synth "
        "glare, and airy 3D stereo room depth on percussion"
    ),
    "tech_house": (
        "expensive vinyl-press warmth: tactile 90-180 Hz kick-bass chest punch, spacious clean "
        "midrange pocket, smooth ear-friendly highs with zero 3-5 kHz plastic fizz, and wide "
        "immersive stereo percussion over a laser-focused mono low end"
    ),
    "speed_garage": (
        "heavy UK sound-system weight (45-90 Hz clean mono sub + warm gritty 140-320 Hz bass "
        "harmonics), snappy transient drums without ear-fatiguing 3-5 kHz digital harshness, "
        "and crisp analog top-end sheen"
    ),
    "bassline": (
        "deep pure mono sub impact (<110 Hz) paired with crisp bouncy FM/organ upper-bass knock "
        "(120-380 Hz) that translates on club rigs and phone speakers, zero muddy 300 Hz "
        "boxiness, zero brostep screech, and smooth non-fatiguing highs"
    ),
}

# Wave 42: 4-Pillar "Booly Signature" Uniqueness Thumbprint (distinctive human-producer marks)
BOOLY_SIGNATURE_TURNAROUNDS: tuple[str, ...] = (
    "surgical 1-beat pre-drop silence cutout exposing the dry hook before Beat 1 slams",
    "bubbly syncopated FM/organ bass answer filling natural 1-bar breath pockets",
    "short mono-safe stereo-side dub stab tail echoing out of bar-8 turnarounds",
    "lifted Drop 2 octave-switch and wider swung 16th hi-hat air payoff",
)


def _stable_idx(salt: str, n: int) -> int:
    if n <= 0:
        return 0
    digest = hashlib.sha256(salt.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % n


def normalize_arrangement_style(raw: str | None) -> ArrangementStyle | None:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned or cleaned == "auto":
        return None
    aliases: dict[str, ArrangementStyle] = {
        "hook_tease_club": "hook_tease_club",
        "hook_tease": "hook_tease_club",
        "natural_record": "hook_tease_club",
        "club_edit": "hook_tease_club",
        "cold_drop_anthem": "cold_drop_anthem",
        "cold_drop": "cold_drop_anthem",
        "anthem": "cold_drop_anthem",
        "rule_breaker": "cold_drop_anthem",
        "hypnotic_roller": "hypnotic_roller",
        "roller": "hypnotic_roller",
        "deep_roller": "hypnotic_roller",
    }
    return aliases.get(cleaned)


def resolve_arrangement_style(
    *,
    explicit_style: str | None = None,
    target_genre: str = "uk_garage",
    melodic_density: str = "bass_hook_stabs",
    creative_prompt: str = "",
    attempt_index: int = 0,
    seed_salt: str = "",
) -> ArrangementStyle:
    """Select an authentic, non-textbook club arrangement style (rotating cleanly on retries)."""
    parsed = normalize_arrangement_style(explicit_style)
    if parsed is not None:
        return parsed

    low = (creative_prompt or "").lower()
    if any(k in low for k in ("cold drop", "instant hook", "radio hit", "festival anthem")):
        return "cold_drop_anthem"
    if any(k in low for k in ("hypnotic roller", "deep roller", "minimal roller", "afterhours")):
        return "hypnotic_roller"

    if attempt_index > 0:
        # Rotate cleanly across styles when Autopilot retries a failed take
        return VALID_ARRANGEMENT_STYLES[attempt_index % len(VALID_ARRANGEMENT_STYLES)]

    genre_key = (target_genre or "uk_garage").strip().lower()
    if melodic_density == "percussive_raw" and genre_key == "tech_house":
        return "hypnotic_roller"

    # Default: modern pro-DJ hook-tease record opening (magnetic from bar 1, zero dead 16-bar loop)
    if seed_salt and _stable_idx(f"arr::{genre_key}::{seed_salt}", 5) == 4:
        return "cold_drop_anthem"
    return "hook_tease_club"


def compose_hit_producer_blueprint(
    *,
    target_genre: str = "uk_garage",
    resolved_bpm: float = 132.0,
    melodic_density: str = "bass_hook_stabs",
    vocal_mode: str = "build_hook_only",
    creative_prompt: str = "",
    explicit_arrangement_style: str | None = None,
    attempt_index: int = 0,
    seed_salt: str = "",
) -> HitProducerBlueprint:
    """Build a seasoned hit-producer creative, psychoacoustic & non-textbook arrangement plan."""
    genre_key = (target_genre or "uk_garage").strip().lower()
    if genre_key not in ("uk_garage", "speed_garage", "bassline", "tech_house"):
        genre_key = "uk_garage"

    # Detect warm House / Jackin' UK House sub-lane under tech_house when BPM <= 127.5
    low_prompt = (creative_prompt or "").lower()
    is_warm_house = genre_key == "tech_house" and (
        resolved_bpm <= 127.5
        or any(k in low_prompt for k in ("deep house", "jackin", "uk house", "juno", "stussy"))
    )
    pool_key = "house_warm" if is_warm_house else genre_key

    centerpieces = _CENTERPIECES_BY_GENRE.get(pool_key, _CENTERPIECES_BY_GENRE["uk_garage"])
    ear_candies = _EAR_CANDY_BY_GENRE.get(genre_key, _EAR_CANDY_BY_GENRE["uk_garage"])
    tone = _PSYCHOACOUSTIC_TONE_DIRECTIVES.get(
        genre_key, _PSYCHOACOUSTIC_TONE_DIRECTIVES["uk_garage"]
    )

    salt = (
        f"{pool_key}:{melodic_density}:{vocal_mode}:{attempt_index}:{seed_salt}:{low_prompt[:60]}"
    )
    centerpiece = centerpieces[_stable_idx(f"cp::{salt}", len(centerpieces))]
    ear_candy = ear_candies[_stable_idx(f"ec::{salt}", len(ear_candies))]

    if melodic_density == "percussive_raw":
        centerpiece = (
            "unmistakable hypnotic rhythmic bass-and-percussion hook with bold negative space, "
            "live swung 909/MPC percussion micro-grooves, and dramatic 1-beat drop cutouts "
            "(zero lush chord pads)"
        )

    arr_style = resolve_arrangement_style(
        explicit_style=explicit_arrangement_style,
        target_genre=genre_key,
        melodic_density=melodic_density,
        creative_prompt=creative_prompt,
        attempt_index=attempt_index,
        seed_salt=salt,
    )

    if arr_style == "cold_drop_anthem":
        arc = (
            "Magnetic 4-bar cold hook/motif tease (instant identity on bar 1) -> tight 4-bar "
            "snare lift into a crisp 1-beat silence breath -> explosive Drop 1 with signature "
            "centerpiece hook & locked sub -> tense 12-bar stripped breakdown reusing the track's "
            "own filtered motif (zero genre switch) -> harder Drop 2 switch-up with octave/perc "
            "escalation -> clean musical 8-bar DJ mix-out."
        )
        intro_tag = "[Intro - 4-Bar Magnetic Hook Tease, Tight Swung Groove]"
        build_tag = "[Build - Rising Percussion Tension, 1-Beat Silence Cutout]"
        drop1_tag = "[Drop 1 - Explosive Signature Centerpiece Hook & Locked Club Pocket]"
        break_tag = "[Breakdown - Stripped Tension Reusing Track Motif, Filtered Sub Breath]"
        drop2_tag = "[Drop 2 - Harder Bass Switch-Up, Added Percussion & Peak Energy]"
        outro_tag = "[Outro - Clean Musical 8-Bar DJ Groove Taper]"
    elif arr_style == "hypnotic_roller":
        arc = (
            "Locked 8-bar rolling swung percussion + filtered bass tease (no robotic loop) -> "
            "seamless filter-opening lift with subtle 1-beat kick breath -> deeply hypnotic "
            "Drop 1 with 4-bar micro-percussion evolution -> stripped tension groove break -> "
            "elevated Drop 2 with extra top percussion & bass turnaround -> smooth 8-bar mix-out."
        )
        intro_tag = "[Intro - 8-Bar Rolling Swung Drums & Filtered Bass Tease]"
        build_tag = "[Build - Smooth Filter Opening & 1-Beat Kick Breath]"
        drop1_tag = "[Drop 1 - Hypnotic Rolling Bass & Evolving 4-Bar Micro-Groove]"
        break_tag = "[Breakdown - Stripped Kickless Percussion & Sub Hum Tension]"
        drop2_tag = "[Drop 2 - Elevated Rolling Pocket, Added Shakers & Bass Variation]"
        outro_tag = "[Outro - Smooth 8-Bar Stripped Percussion Mix-Out]"
    else:
        # `hook_tease_club` (default): modern pro-DJ club weapon (Sammy Virji / PAWSA / Stussy)
        arc = (
            "Tight 8-bar DJ-mixable intro with immediate filtered centerpiece hook/bass tease "
            "(magnetic from second 1, never a dead 16-bar beat loop) -> 4-bar tension build "
            "with crisp 1-beat pre-drop silence breath -> high-impact Drop 1 led by unmistakable "
            "hook & swung pocket -> 12-bar atmospheric tension breakdown built from the track's "
            "own hook (zero genre whiplash) -> nasty evolved Drop 2 switch-up -> clean 8-bar "
            "musical DJ outro."
        )
        intro_tag = "[Intro - 8-Bar Swung Club Groove & Filtered Centerpiece Hook Tease]"
        build_tag = "[Build - Tight Snare Lift, 1-Beat Pre-Drop Silence Breath]"
        drop1_tag = "[Drop 1 - Signature Centerpiece Hook, Locked Mono Sub & Swung Pocket]"
        break_tag = "[Breakdown - Stripped Track-Motif Tension, Filtered Sub & Space]"
        drop2_tag = "[Drop 2 - Harder Bassline Switch-Up, Extra Ear-Candy & Peak Lift]"
        outro_tag = "[Outro - Clean Musical 8-Bar DJ Groove Taper]"

    return HitProducerBlueprint(
        genre_key=genre_key,
        arrangement_style=arr_style,
        centerpiece_hook=centerpiece,
        ear_candy_directive=ear_candy,
        psychoacoustic_tone=tone,
        arrangement_arc=arc,
        intro_section_tag=intro_tag,
        build_section_tag=build_tag,
        drop1_section_tag=drop1_tag,
        breakdown_section_tag=break_tag,
        drop2_section_tag=drop2_tag,
        outro_section_tag=outro_tag,
    )
