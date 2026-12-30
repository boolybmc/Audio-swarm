import type { Context } from "hono";
import { z } from "zod";
import { sha256Hex, utcDayKey } from "./auth_guard";
import type { RadarEnv } from "./types";

const DEFAULT_GITHUB_REPO = "boolybmc/Audio-swarm";
const GEMINI_BRIEF_MODEL = "gemini-3.5-flash-lite";

export const DIRECTOR_GENRES = [
  "uk_garage",
  "speed_garage",
  "bassline",
  "tech_house",
] as const;
export type DirectorGenre = (typeof DIRECTOR_GENRES)[number];

export const DIRECTOR_MODES = [
  "originals_only",
  "remixes_only",
  "mixed_auto",
] as const;
export type DirectorMode = (typeof DIRECTOR_MODES)[number];

export const VOCAL_STYLES = [
  "chopped_ukg",
  "soulful_hook",
  "minimal_spoken",
  "instrumental_dub",
] as const;
export type VocalStyle = (typeof VOCAL_STYLES)[number];

export const VOCAL_MODES = [
  "auto",
  "build_hook_only",
  "micro_chops",
  "deadpan_mantra",
  "instrumental_dub",
  "short_vocal_hook",
] as const;
export type VocalMode = (typeof VOCAL_MODES)[number];

export const MELODIC_DENSITIES = [
  "auto",
  "percussive_raw",
  "bass_hook_stabs",
  "melodic_soul",
] as const;
export type MelodicDensity = (typeof MELODIC_DENSITIES)[number];

export interface ArtistDnaEntry {
  id: string;
  name: string;
  genre: DirectorGenre;
  substyle: string;
  sweet_bpm: number;
  swing_pct: number;
  preferred_keys: string[];
  reference_vibes: string[];
  drum_dna: string;
  bass_dna: string;
  chord_synth_dna: string;
  vocal_dna: string;
  mix_texture: string;
  arrangement_arc: string;
}

export interface OriginalityTwistEntry {
  id: string;
  label: string;
  directive: string;
}

export const GLOBAL_ANTI_AI_NEGATIVE_PROMPT =
  "metallic hi-hat sheen, sterile quantized robot drums, plastic diffusion fizz, vocoder smear, generic EDM pop supersaw riser, flat brickwalled dynamics, muddy 300Hz low-mid buildup, phasey stereo sub-bass, vocal bleed, cheesy lyric cliches";

const CAMELOT_TO_MUSICAL: Record<string, string> = {
  "1A": "Ab minor",
  "2A": "Eb minor",
  "3A": "Bb minor",
  "4A": "F minor",
  "5A": "C minor",
  "6A": "G minor",
  "7A": "D minor",
  "8A": "A minor",
  "9A": "E minor",
  "9B": "G major",
  "10A": "B minor",
  "11A": "F# minor",
  "12A": "Db minor",
};

const VOCAL_DIRECTIVES: Record<VocalStyle, string> = {
  chopped_ukg:
    "Chopped rhythmic UK vocal syllables and pitched R&B micro-slices sidechained tightly to the kick, leaving spacious club groove between hooks",
  soulful_hook:
    "Warm soulful vocal hook with crisp studio presence, tasteful dub-delay throws on phrase endings, and dry intimate pocket",
  minimal_spoken:
    "Charismatic bone-dry spoken/deadpan club vocal refrain tucked cleanly above the percussion pocket with zero cheesy pop melody",
  instrumental_dub:
    "Strictly instrumental club dubplate — zero lead vocals, letting drums, sub-bass, chord stabs, and percussion carry full dancefloor tension",
};

export const ORIGINALITY_TWISTS: readonly OriginalityTwistEntry[] = [
  {
    id: "drop2_bass_switch",
    label: "Drop 2 Bass Topology Switch",
    directive:
      "Drop 1 locks a bouncy percussive FM organ bassline while Drop 2 opens the low-pass filter wider with an octave-jumping syncopated sub counter-riff and lifted 909 open-hat energy (maintaining tight 4x4 kick and beats 2 & 4 clap)",
  },
  {
    id: "fakeout_bar_stop",
    label: "1-Bar Club Fakeout Stop",
    directive:
      "Insert a dramatic 1-bar dry vocal/drum-fill fakeout right before Drop 1 lands so the sub hits with maximum club contrast",
  },
  {
    id: "dub_chord_echo",
    label: "Tape-Delayed Dub Chord Pocket",
    directive:
      "Weave sparse tape-echoed minor-9th dub stabs with spring-reverb tails tucked behind the percussion pocket",
  },
  {
    id: "perc_live_break",
    label: "Organic Live Percussion Breakdown",
    directive:
      "Strip the mid-track breakdown to live bongos, swung rimshots, and filtered chord swells before snapping back into the drop",
  },
  {
    id: "call_response_chop",
    label: "Call-and-Response Micro-Vocal Hook",
    directive:
      "Use rhythmic pitched vocal-syllable chops as a percussive call-and-response instrument trading bars with the bass stab",
  },
  {
    id: "acid_303_tension",
    label: "Subtle Resonant Filter Automation",
    directive:
      "Introduce an evolving analog resonant low-pass filter counter-line that opens gradually across the final 16 bars of Drop 2",
  },
  {
    id: "poly_organ_counter",
    label: "Off-Beat Staccato Organ Counter-Rhythm",
    directive:
      "Layer syncopated staccato Korg M1 / Juno chord hits on off-beat 16ths leaving bar 4 wide open for drum-fill groove",
  },
  {
    id: "minimal_sub_pocket",
    label: "Hypnotic Space-First Minimal Pocket",
    directive:
      "Keep arrangement surgically sparse — only 3–4 focal elements active at once so kick, sub, and swung hats carry massive club authority",
  },
];

export const ARTIST_DNA_CATALOG: readonly ArtistDnaEntry[] = [
  {
    id: "sammy_virji",
    name: "Sammy Virji",
    genre: "uk_garage",
    substyle: "High-Energy Nu-UKG / Bounce",
    sweet_bpm: 134,
    swing_pct: 58.5,
    preferred_keys: ["4A", "5A", "6A", "8A"],
    reference_vibes: ["Shella Verse", "If U Need It", "Daga Da"],
    drum_dna:
      "Tight shuffled 2-step UKG kit, woody snare ghost hits, hyper-clean skippy closed hats, crisp open-hat choke on off-beats",
    bass_dna:
      "Bouncy FM rubber bass and pitch-bent warm Reese swells locked strictly mono under 120 Hz with punchy sub attack",
    chord_synth_dna:
      "Bright staccato minor-7th Rhodes & M1 house organ stabs with playful syncopation",
    vocal_dna:
      "Chopped rhythmic UK vocal hooks and pitched R&B micro-slices tightly sidechained to the kick",
    mix_texture:
      "Modern club-bright top end without harsh 8 kHz fizz, massive tight sub punch, clean vocal clarity",
    arrangement_arc:
      "16-bar DJ percussive intro -> playful vocal tease -> 1-bar drum fill fakeout -> bouncy 2-step Drop 1 -> stripped chord breakdown -> heavier bass-modulated Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "interplanetary_criminal",
    name: "Interplanetary Criminal",
    genre: "uk_garage",
    substyle: "Raw 90s Vinyl 2-Step & Dark UKG",
    sweet_bpm: 133,
    swing_pct: 60.0,
    preferred_keys: ["2A", "4A", "5A", "9A"],
    reference_vibes: ["B.O.T.A.", "In My Arms", "Sensational"],
    drum_dna:
      "Gritty 90s sampler-crunch 2-step drums, heavy 60% MPC swing, snappy rimshot-layered snare, dusty shuffled hi-hat loops",
    bass_dna:
      "Deep dub-weight sine sub and raw detuned square/Reese basslines with lo-fi filter saturation",
    chord_synth_dna:
      "Moody minor-9th dusty Juno pads, classic 90s piano/organ house stabs with subtle tape wobble",
    vocal_dna: "Soulful 90s diva vocal slices and pitched garage hooks with warm analog plate tail",
    mix_texture:
      "Warm 12-bit sampler grit, subtle vinyl room glue, thick analog low-end weight, zero sterile digital sheen",
    arrangement_arc:
      "16-bar dusty drum-tool intro -> moody chord filter rise -> raw 2-step Drop 1 -> atmospheric rave-pad breakdown -> heavyweight sub-driven Drop 2 -> 16-bar percussive outro",
  },
  {
    id: "conducta",
    name: "Conducta",
    genre: "uk_garage",
    substyle: "Kiwi-Style Crisp Nu-UKG",
    sweet_bpm: 132,
    swing_pct: 59.0,
    preferred_keys: ["6A", "7A", "8A", "10A"],
    reference_vibes: ["Whippet", "Ladbroke Grove", "Time"],
    drum_dna:
      "Razor-sharp shuffled 2-step pocket, snappy dry snare, intricate micro-swung shaker & tambourine groove, tight wooden perc accents",
    bass_dna:
      "Warm rolling sub-bass with nimble syncopated octave jumps and clean analog low-pass movement",
    chord_synth_dna: "Lush Neo-Soul minor-9th Fender Rhodes chords and silky detuned synth plucks",
    vocal_dna:
      "Slick chopped R&B vocal stutters and airy falsetto hooks woven rhythmically into the 2-step pocket",
    mix_texture: "Ultra-clean London club clarity, warm round sub, tactile dry drum transients",
    arrangement_arc:
      "16-bar skippy hat & rimshot intro -> Rhodes chord bloom -> ultra-tight 2-step Drop 1 -> soulful vocal-chop breakdown -> elevated percussive Drop 2 -> 16-bar clean DJ outro",
  },
  {
    id: "oppidan",
    name: "Oppidan",
    genre: "uk_garage",
    substyle: "Percussive NUKG / 4x4 Hybrid",
    sweet_bpm: 134,
    swing_pct: 58.0,
    preferred_keys: ["4A", "5A", "8A", "11A"],
    reference_vibes: ["Mr. Sandman", "Armed & Dangerous", "See You"],
    drum_dna:
      "Hyper-detailed percussive UKG switching seamlessly between skippy 2-step and rolling 4x4 kicks, tight woodblock syncopation",
    bass_dna:
      "Rubberized plucky FM bass alternating with booming sub-bass glides and punchy mid-bass growls",
    chord_synth_dna: "Minimal dark staccato stabs and sparse glassy synth bells leaving room for drums",
    vocal_dna: "Crisp chopped vocal phrases treated like rhythmic drum hits with tight gate tails",
    mix_texture: "Surgical transient snap, punchy mono sub-bass, wide stereo percussion ear-candy",
    arrangement_arc:
      "16-bar percussive DJ intro -> chopped vocal build -> 2-step Bounce Drop 1 -> drum-focused tension break -> 4x4 energy-lift Drop 2 -> 16-bar drum outro",
  },
  {
    id: "disclosure",
    name: "Disclosure",
    genre: "uk_garage",
    substyle: "Polished Hardware UKG / Deep House",
    sweet_bpm: 128,
    swing_pct: 57.5,
    preferred_keys: ["5A", "6A", "8A", "9A"],
    reference_vibes: ["Latch", "When A Fire Starts To Burn", "She's Gone, Dance On"],
    drum_dna:
      "Punchy Roland TR-909 meets shuffled UKG swing, crisp layered claps, rolling live-feel 16th hi-hat groove with velocity accenting",
    bass_dna:
      "Iconic analog Moog/Juno bouncy sub-bass with snappy filter envelope pluck and lush low-end warmth",
    chord_synth_dna:
      "Rich polyphonic Prophet/Juno minor-9th and major-7th chord progressions with warm chorus width",
    vocal_dna:
      "Expressive pitched soulful vocal hooks and gospel-inflected sample chops with pristine studio compression",
    mix_texture:
      "Hi-fi analog hardware warmth, wide glossy stereo chords anchored by dead-center mono kick and sub",
    arrangement_arc:
      "16-bar DJ groove intro -> lush chord progression reveal -> infectious bouncy Drop 1 -> synth filter-sweep breakdown -> euphoric full-layer Drop 2 -> 16-bar club outro",
  },
  {
    id: "mj_cole",
    name: "MJ Cole",
    genre: "uk_garage",
    substyle: "Classic Lush Musical 2-Step",
    sweet_bpm: 131,
    swing_pct: 61.0,
    preferred_keys: ["4A", "7A", "8A", "9A"],
    reference_vibes: ["Sincere", "Crazy Love", "Wondering Why"],
    drum_dna:
      "Silky deeply swung 61% 2-step groove, delicate brushed hats, crisp rimshot snare, warm analog kick thump",
    bass_dna:
      "Smooth gliding sine sub-bass and melodic warm synth bass walking effortlessly under jazz-tinged chords",
    chord_synth_dna:
      "Sophisticated Fender Rhodes minor-11th voicings, warm string swells, and delicate bell counter-melodies",
    vocal_dna: "Intimate emotive vocal phrasing with tasteful dub-delay throws and silky harmonies",
    mix_texture: "Timeless late-90s West London studio sheen, airy organic highs, velvety sub-bass",
    arrangement_arc:
      "16-bar swung percussion intro -> lush Rhodes & strings bloom -> silky 2-step Drop 1 -> stripped jazz-chord breakdown -> rich string-backed Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "overmono",
    name: "Overmono",
    genre: "uk_garage",
    substyle: "Widescreen Emotional Breakbeat UKG",
    sweet_bpm: 135,
    swing_pct: 56.5,
    preferred_keys: ["2A", "4A", "9A", "11A"],
    reference_vibes: ["So U Kno", "Good Lies", "Bby"],
    drum_dna:
      "Hypnotic broken-beat UKG drums, crisp chopped breakbeats blended with modern punchy kicks, organic snare roll fills",
    bass_dna:
      "Massive warm analog sub-bass swells and gritty saturated mid-bass pulses breathing with the breakbeat",
    chord_synth_dna:
      "Euphoric melancholic detuned analog pads, shimmering arpeggios, and widescreen stereo tape echoes",
    vocal_dna:
      "Haunting pitched chopped R&B vocal loops drenched in subtle cavernous shimmer reverb",
    mix_texture:
      "Cinematic analog tape saturation, deep cavernous space around razor-tight dry drums, zero digital harshness",
    arrangement_arc:
      "16-bar hypnotic percussive intro -> haunting vocal loop fade-in -> widescreen emotional Drop 1 -> sprawling pad breakdown -> euphoric break-driven Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "mph",
    name: "MPH",
    genre: "uk_garage",
    substyle: "Dark Technical Club UKG",
    sweet_bpm: 134,
    swing_pct: 57.5,
    preferred_keys: ["4A", "5A", "6A", "12A"],
    reference_vibes: ["Raw", "One Sixty", "Control"],
    drum_dna:
      "Clinical high-impact UKG drums, punchy clipped kick, snappy tight snare, hyper-grooved 16th hat shuffle",
    bass_dna:
      "Surgical modulated neuro-Reese and tight FM bass stabs anchored by a rock-solid pure mono sub",
    chord_synth_dna: "Moody atmospheric warehouse stabs and dark minor-key synth textures",
    vocal_dna: "Minimal dark pitched vocal hooks and atmospheric warehouse shouts used sparingly",
    mix_texture: "Sound-system tuned weight, ultra-clean low-mid separation, razor transient punch",
    arrangement_arc:
      "16-bar DJ drum intro -> dark tension swell -> surgical bass-led Drop 1 -> moody atmospheric breakdown -> double-time bass switch Drop 2 -> 16-bar club outro",
  },
  {
    id: "salute",
    name: "Salute",
    genre: "uk_garage",
    substyle: "Euphoric French-Touch Meets UKG",
    sweet_bpm: 133,
    swing_pct: 57.0,
    preferred_keys: ["6A", "8A", "9B", "11A"],
    reference_vibes: ["Wait For It", "Joy", "System"],
    drum_dna:
      "Uplifting driving 4x4/2-step hybrid groove, crisp shuffled hats, crunchy filtered disco-house claps, energetic tom fills",
    bass_dna: "Funky rubbery analog bassline with warm filter pumping and ecstatic octave leaps",
    chord_synth_dna:
      "Sun-drenched filter-swept French-house chords, glittering Rhodes riffs, and bright staccato synth stabs",
    vocal_dna: "Uplifting sped-up soulful vocal chops with sidechain pumping glow",
    mix_texture: "Warm French-touch compressor pump, vibrant mid-range glow, clean punchy low end",
    arrangement_arc:
      "16-bar filtered groove intro -> chord filter opening -> euphoric Drop 1 -> joyful vocal-chop breakdown -> full-filter ecstatic Drop 2 -> 16-bar club outro",
  },
  {
    id: "higgo",
    name: "Higgo",
    genre: "uk_garage",
    substyle: "Warm Melodic 2-Step & Summer UKG",
    sweet_bpm: 132,
    swing_pct: 59.0,
    preferred_keys: ["5A", "7A", "8A", "10A"],
    reference_vibes: ["Sleeping Alone", "Living Without You", "I Just Wanna"],
    drum_dna: "Silky swung 2-step drums, crisp shakers, warm bouncy kick, clean ghost snares",
    bass_dna: "Bouncy round sub-bass and melodic UKG organ bass hooks sitting warmly in the mix",
    chord_synth_dna: "Warm sunset Rhodes chords, glossy analog pad layers, and subtle harp plucks",
    vocal_dna: "Catchy melodic chopped vocal hooks with clean delay throws",
    mix_texture: "Smooth warm modern UKG master, silky highs, clean club punch",
    arrangement_arc:
      "16-bar swung DJ intro -> sunset Rhodes build -> bouncy melodic Drop 1 -> warm vocal breakdown -> lush layered Drop 2 -> 16-bar mix-out",
  },
  {
    id: "silva_bumpa",
    name: "Silva Bumpa",
    genre: "speed_garage",
    substyle: "Modern Sheffield Speed Garage / 4x4",
    sweet_bpm: 136,
    swing_pct: 57.0,
    preferred_keys: ["4A", "5A", "6A", "9A"],
    reference_vibes: ["Feel It", "Don't Wanna", "In The Club"],
    drum_dna:
      "Pounding 4x4 speed garage kick, heavy swung off-beat hi-hats, crunchy 909 clap, rolling tom fills",
    bass_dna:
      "Signature warped time-stretched Reese bassline with resonant low-pass sweeps and chest-rattling mono sub",
    chord_synth_dna: "Classic 90s house organ/piano stabs and moody warehouse dub chords",
    vocal_dna: "Pitched-up 90s house diva vocal hooks chopped tightly on the off-beats",
    mix_texture:
      "Raw late-90s dubplate punch fused with modern sub clarity and zero muddy 300 Hz bloat",
    arrangement_arc:
      "16-bar 4x4 DJ intro -> vocal & warped-bass tease -> 1-bar snare roll -> heavy Speed Garage Drop 1 -> diva vocal breakdown -> twisted Reese Drop 2 -> 16-bar club outro",
  },
  {
    id: "main_phase",
    name: "Main Phase",
    genre: "speed_garage",
    substyle: "Underground Dub Speed Garage",
    sweet_bpm: 136,
    swing_pct: 58.0,
    preferred_keys: ["2A", "4A", "5A", "12A"],
    reference_vibes: ["It's About Time", "Smoke", "Back 2 Back"],
    drum_dna:
      "Deep swung 4x4/broken UKG hybrid drums, crisp rimshots, rolling 16th ride/hat shuffle, dusty breakbeat accents",
    bass_dna: "Weighty dub-techno sub-bass paired with grimy resonant warped bass swells",
    chord_synth_dna: "Hypnotic tape-delayed minor dub stabs and dark analog warehouse textures",
    vocal_dna: "Sparse dub-echoed vocal phrases and sound-system chants",
    mix_texture: "Deep underground sound-system weight, warm analog saturation, cavernous dub tails",
    arrangement_arc:
      "16-bar rolling percussion intro -> tape-dub chord swell -> heavyweight Drop 1 -> hypnotic dub-delay breakdown -> pressure-packed Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "bushbaby",
    name: "Bushbaby",
    genre: "speed_garage",
    substyle: "High-Octane Speed Garage Bounce",
    sweet_bpm: 136,
    swing_pct: 56.5,
    preferred_keys: ["4A", "6A", "8A", "9A"],
    reference_vibes: ["Woman's Touch", "Try Me", "All Night"],
    drum_dna:
      "Punchy club-weapon 4x4 kick, razor-crisp off-beat open hats, energetic clap rolls, skippy ghost percussion",
    bass_dna:
      "Snappy wobbly speed-garage sub-bass and bouncy mid-bass stabs with aggressive sidechain pump",
    chord_synth_dna: "Bright staccato organ & brassy rave stabs punctuating the groove",
    vocal_dna: "Infectious soulful R&B vocal hooks sliced cleanly over the 4x4 bounce",
    mix_texture: "Peak-time club loudness, crisp upper mids, sub-bass pinned dead center",
    arrangement_arc:
      "16-bar DJ weapon intro -> soulful vocal build -> explosive 4x4 Drop 1 -> vocal breakdown -> warped bass-switch Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "chris_lorenzo",
    name: "Chris Lorenzo",
    genre: "bassline",
    substyle: "UK Bass House / Modern Bassline",
    sweet_bpm: 132,
    swing_pct: 54.0,
    preferred_keys: ["4A", "5A", "8A", "11A"],
    reference_vibes: ["California Dreamin'", "MAMI", "Pump"],
    drum_dna:
      "Heavy festival-ready 4x4 house/bassline kick, razor-sharp clap, tight driving closed hats, surgical snare builds",
    bass_dna:
      "Sculpted squelchy FM/wavetable bass hooks with crisp mid-range growl riding over an immovable sine sub",
    chord_synth_dna: "Minimal dark stabs and laser-focused synth ear-candy",
    vocal_dna: "Attitude-heavy rhythmic spoken/rap vocal hooks sitting bone-dry on top of the groove",
    mix_texture: "Ultra-tight modern engineering, massive chest punch, zero wasted frequencies",
    arrangement_arc:
      "16-bar tight club intro -> dry vocal hook build -> massive sculpted bass Drop 1 -> tension percussion breakdown -> filthier modulated Drop 2 -> 16-bar DJ mix-out",
  },
  {
    id: "flava_d",
    name: "Flava D",
    genre: "bassline",
    substyle: "Melodic Bassline / 4x4 Garage",
    sweet_bpm: 138,
    swing_pct: 55.0,
    preferred_keys: ["5A", "6A", "8A", "10A"],
    reference_vibes: ["Rhythm & Gash", "In The Dance", "Womp"],
    drum_dna:
      "Fast crisp 4x4 bassline kick, snappy garage claps, hyper-skippy 16th hats, grime-influenced rimshot fills",
    bass_dna:
      "Gritty Sheffield organ-wobble bassline and articulated sub glides with rapid LFO pitch modulation",
    chord_synth_dna: "Catchy minor-key organ & glassy grime synth plucks driving the melody",
    vocal_dna: "Crisp UK vocal chops and urgent club vocal hooks",
    mix_texture: "High-voltage UK club clarity, tight fast low end, razor-clean transient separation",
    arrangement_arc:
      "16-bar fast 4x4 intro -> organ-riff tease -> high-octane Bassline Drop 1 -> melodic breakdown -> double-switch wobble Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "zero_uk",
    name: "Zero (UK)",
    genre: "bassline",
    substyle: "Heavy Modulated UK Bassline",
    sweet_bpm: 138,
    swing_pct: 54.0,
    preferred_keys: ["4A", "5A", "9A", "12A"],
    reference_vibes: ["Pay For Thrills", "Breathe", "Rave"],
    drum_dna: "Pounding 138 BPM 4x4 kick, razor-crisp metallic snares, rapid hi-hat rolls",
    bass_dna: "Aggressive filtered bassline growls and deep oscillating Reese subs tightly mono-locked",
    chord_synth_dna: "Eerie atmospheric warehouse pads and sharp rave stabs",
    vocal_dna: "Dark chopped vocal hooks and moody MC-style vocal cuts",
    mix_texture: "Heavyweight rave sound-system punch, zero harsh distortion, sub locked mono",
    arrangement_arc:
      "16-bar rave drum intro -> dark atmosphere build -> seismic Bassline Drop 1 -> atmospheric tension breakdown -> switch-up bass Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "chris_lake",
    name: "Chris Lake",
    genre: "tech_house",
    substyle: "Surgical Peak-Time Tech House",
    sweet_bpm: 128,
    swing_pct: 53.0,
    preferred_keys: ["4A", "5A", "6A", "8A"],
    reference_vibes: ["Turn Off The Lights", "Beggin'", "In The Yuma"],
    drum_dna:
      "World-class surgical 4x4 kick, razor-tight crisp clap, hypnotic swung shaker groove, micro-edited percussive ear-candy every 4 bars",
    bass_dna:
      "Fat rolling analog Roland SH-101 / Moog sub-bass with playful syncopated octave bumps and airtight kick-sub phase lock",
    chord_synth_dna:
      "Minimal quirky analog bleeps, tension-building pitch risers, and sharp staccato synth hooks",
    vocal_dna:
      "Charismatic dry deadpan spoken/sung club vocal hooks with cheeky call-and-response phrasing",
    mix_texture:
      "Reference-grade club master clarity, ultra-dry punchy vocals, cavernous sub headroom, zero clutter",
    arrangement_arc:
      "16-bar stripped kick-hat intro -> quirky vocal hook tease -> surgical 1-bar silence fakeout -> rolling Tech House Drop 1 -> tense breakdown -> peak Drop 2 -> 16-bar DJ mix-out",
  },
  {
    id: "pawsa",
    name: "PAWSA",
    genre: "tech_house",
    substyle: "Hypnotic Minimal Tech / Solid Grooves",
    sweet_bpm: 129,
    swing_pct: 55.0,
    preferred_keys: ["5A", "6A", "8A", "9A"],
    reference_vibes: ["TOO COOL TO BE CARELESS", "PICK UP THE PHONE", "DIRTY CASH"],
    drum_dna:
      "Deeply hypnotic swung 909 drums, tight dry rimshots, relentless crisp off-beat hat shuffle, funky micro-percussion loops",
    bass_dna:
      "Infectious funky walking analog sub-bass groove with subtle saturation and locked 16th-note pocket",
    chord_synth_dna: "Ultra-minimal funky stab accents and dark filtered chord swells",
    vocal_dna: "Confident hip-hop/soul-inflected vocal loops and dry rhythmic spoken refrains",
    mix_texture: "Raw vinyl-club punch, warm analog bus glue, razor-clean minimal headroom",
    arrangement_arc:
      "16-bar hypnotic drum-tool intro -> dry vocal refrain entry -> stripped funky Drop 1 -> groove-locked tension breakdown -> relentless rolling Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "michael_bibi",
    name: "Michael Bibi",
    genre: "tech_house",
    substyle: "Raw Rolling Solid Grooves Tech House",
    sweet_bpm: 129,
    swing_pct: 54.5,
    preferred_keys: ["4A", "5A", "7A", "8A"],
    reference_vibes: ["Hanging Tree", "Different Side", "Got The Fire"],
    drum_dna:
      "Relentless rolling club kick, snappy tight snare/clap, driving swung 16th shakers, organic conga hits",
    bass_dna: "Heavy warm booming low-end bassline rolling smoothly under a dark hypnotic groove",
    chord_synth_dna: "Dark atmospheric warehouse stabs and hypnotic looping synth motifs",
    vocal_dna: "Gritty looped vocal chants and eerie pitched vocal snippets with dub echo throws",
    mix_texture: "Sweaty underground Ibiza/London terrace weight, thick warm low-end, organic human drum feel",
    arrangement_arc:
      "16-bar rolling percussion intro -> hypnotic chant fade-in -> deep driving Drop 1 -> tribal percussive breakdown -> relentless terrace Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "cloonee",
    name: "Cloonee",
    genre: "tech_house",
    substyle: "Bouncy Cheeky Club Tech House",
    sweet_bpm: 128,
    swing_pct: 54.0,
    preferred_keys: ["4A", "6A", "8A", "10A"],
    reference_vibes: ["Sippin' Yak", "Sun Goes Down", "Stephanie"],
    drum_dna:
      "Bouncy ultra-punchy 4x4 kick, snappy claps, tight swung closed hats, crisp Latin-groove rim percussion",
    bass_dna: "Rubberized bouncy sub-bass with playful syncopated slides and tight sidechain bounce",
    chord_synth_dna: "Sparse horn/brass stabs and quirky minimal synth bleeps",
    vocal_dna: "Bold rhythmic rap/club vocal loops sitting front-and-center with crisp slap-delay accents",
    mix_texture: "Loud, clean, bouncy club mix with massive low-end snap and zero mud",
    arrangement_arc:
      "16-bar bouncy DJ intro -> cheeky vocal hook tease -> punchy Drop 1 -> percussion & vocal breakdown -> heavy groove-switch Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "mau_p",
    name: "Mau P",
    genre: "tech_house",
    substyle: "Dark Driving Electro-Tech House",
    sweet_bpm: 128,
    swing_pct: 52.5,
    preferred_keys: ["4A", "5A", "9A", "12A"],
    reference_vibes: ["Drugs From Amsterdam", "Gimme That Bounce", "MERTHER"],
    drum_dna:
      "Thunderous tight 4x4 kick, industrial-clean claps, driving metallic-free 16th hats, dramatic drum-fill turns",
    bass_dna: "Dark growling analog/acid sub-bass with massive warehouse presence and surgical low-end control",
    chord_synth_dna: "Gritty dark analog lead hooks, acid 303 accents, and tense rave sirens",
    vocal_dna: "Deadpan hypnotic club vocal hooks with dark swagger",
    mix_texture: "Widescreen warehouse authority, aggressive analog warmth, razor-sharp kick-bass alignment",
    arrangement_arc:
      "16-bar driving warehouse intro -> dark bass tease -> thunderous Drop 1 -> dramatic tension breakdown -> acid-layered peak Drop 2 -> 16-bar DJ mix-out",
  },
  {
    id: "chris_stussy",
    name: "Chris Stussy",
    genre: "tech_house",
    substyle: "Deep Hypnotic Minimal / House",
    sweet_bpm: 130,
    swing_pct: 56.5,
    preferred_keys: ["6A", "7A", "8A", "9A"],
    reference_vibes: ["All Night Long", "Desire", "Won't Stop (Don't)"],
    drum_dna:
      "Silky deeply swung minimal 909 groove, shimmering crisp hats, warm tight rimshots, rolling subtle shaker beds",
    bass_dna: "Warm hypnotic analog bassline with subtle liquid filter movement and deep round sub weight",
    chord_synth_dna: "Lush deep-house minor-9th Juno pads, spacey dub chords, nostalgic 90s synth warmth",
    vocal_dna: "Dreamy soulful vocal phrases tucked gracefully inside warm tape-echo delays",
    mix_texture: "Velvety analog vinyl warmth, spacious stereo depth, effortless late-night club hypnosis",
    arrangement_arc:
      "16-bar velvety DJ intro -> warm Juno pad entry -> hypnotic rolling Drop 1 -> dreamy dub-chord breakdown -> elevated atmospheric Drop 2 -> 16-bar mix-out",
  },
  {
    id: "mochakk",
    name: "Mochakk",
    genre: "tech_house",
    substyle: "Groovy Brazilian-Inflected Raw Tech House",
    sweet_bpm: 128,
    swing_pct: 55.5,
    preferred_keys: ["5A", "6A", "8A", "10A"],
    reference_vibes: ["Jealous", "Da Fonk", "False Need"],
    drum_dna:
      "Infectious human-played groove with funky syncopated claps, live percussion, swung shaker bursts, analog drum saturation",
    bass_dna: "Funky rubbery analog bassline with expressive pitch bends and warm tube drive",
    chord_synth_dna: "Playful jazzy Rhodes stabs, funky clavinet/synth hits, and raw acid squelches",
    vocal_dna: "Soulful cheeky vocal chops and energetic disco/funk sample hooks",
    mix_texture: "Raw analog console grit, exuberant human swing, massive dancefloor bounce",
    arrangement_arc:
      "16-bar funky percussive intro -> playful stab tease -> infectious groovy Drop 1 -> live-percussion breakdown -> high-energy switch Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "josh_baker",
    name: "Josh Baker",
    genre: "tech_house",
    substyle: "Silky 2026 UK Minimal Deep Tech",
    sweet_bpm: 129,
    swing_pct: 55.5,
    preferred_keys: ["5A", "6A", "7A", "8A"],
    reference_vibes: ["Something To Me", "Back It Up", "Leave A Message"],
    drum_dna:
      "Silky deeply swung minimal 909 kick-and-hat pocket, crisp off-beat open hats, dry rimshots, playful ghost-tom percussion fills",
    bass_dna:
      "Warm rolling rubbery analog sub-bass locking tightly against the 4x4 kick with generous negative space",
    chord_synth_dna:
      "Ultra-sparse dusty minor dub chord whispers and warm tape-delayed synth stabs tucked cleanly in the stereo sides",
    vocal_dna: "Hypnotic 1-to-3 word chopped vocal whispers with crisp stereo dub echoes",
    mix_texture: "Velvety late-night club sheen, warm round mono sub, zero harsh 3-5 kHz glare",
    arrangement_arc:
      "16-bar stripped swung 909 DJ intro -> subtle dub stab tease -> silky rolling Drop 1 -> percussive tension breakdown -> lifted swung-hat Drop 2 -> 16-bar DJ mix-out",
  },
  {
    id: "beltran",
    name: "Beltran",
    genre: "tech_house",
    substyle: "Raw Hypnotic Groove-First Tech House",
    sweet_bpm: 128,
    swing_pct: 54.5,
    preferred_keys: ["4A", "5A", "8A", "9A"],
    reference_vibes: ["Smack Yo'", "Wind 1998", "Bossy"],
    drum_dna:
      "Heavy punchy 4x4 club kick, bone-dry snapping clap on 2 & 4, hypnotic minimal swung 16th hat groove, 2-beat kick drop-outs",
    bass_dna:
      "Elastic bouncy pitch-bent analog sub-bass riff with unmistakable rhythmic swagger and airtight sidechain pump",
    chord_synth_dna:
      "Ultra-minimal dry analog bleeps and quirky 1-note rhythmic synth accents with zero ballad pads",
    vocal_dna:
      "Bone-dry close-mic deadpan 2-to-4 word spoken attitude refrain landing right before a 1-bar silence cutout",
    mix_texture: "Raw loud club-weapon clarity, punchy chest-thumping low end, zero low-mid mud",
    arrangement_arc:
      "16-bar minimal kick-hat DJ intro -> deadpan spoken hook tease -> 1-bar silence cutout -> swaggering Drop 1 -> stripped percussive breakdown -> heavier Drop 2 -> 16-bar DJ outro",
  },
  {
    id: "prospa",
    name: "Prospa",
    genre: "tech_house",
    substyle: "Euphoric UK Rave House / Break-Tech",
    sweet_bpm: 131,
    swing_pct: 55.0,
    preferred_keys: ["6A", "8A", "9A", "11A"],
    reference_vibes: ["Prayer", "If You Want My Loving", "This Rhythm"],
    drum_dna:
      "Crisp punchy 909 club drums fused with subtle classic UK breakbeat layers and driving shuffled hats",
    bass_dna: "Rich warm analog sub-bass with uplifting melodic movement and tight club punch",
    chord_synth_dna: "Euphoric 90s piano & rave-pad chords with lush analog shimmer",
    vocal_dna: "Anthemic soulful house vocal hooks with warm stereo harmonies",
    mix_texture: "Glossy modern UK club warmth, euphoric stereo breadth, razor-tight mono sub",
    arrangement_arc:
      "16-bar driving DJ intro -> euphoric piano/pad build -> anthemic Drop 1 -> emotional vocal breakdown -> peak-time rave Drop 2 -> 16-bar DJ outro",
  },
];

export interface ProducerDirectorConfig {
  id: string;
  enabled: boolean;
  mode: DirectorMode;
  cadence_hours: number;
  genres: DirectorGenre[];
  favorite_artists: string[];
  custom_artists: string[];
  preferred_engine: string;
  target_tracks: number;
  max_attempts: number;
  pass_score_threshold: number;
  session_budget_cap_usd: number;
  daily_budget_cap_usd: number;
  club_humanize_stems: boolean;
  dj_extended_mix: boolean;
  vocal_mode: VocalMode;
  melodic_density: MelodicDensity;
  rights_attestation_confirmed: boolean;
  is_private_unreleased: boolean;
  custom_vibe_note: string;
  last_dispatched_utc: string;
  last_brief: Record<string, unknown>;
  today_utc: string;
  today_spent_usd: number;
  total_sessions_dispatched: number;
  updated_utc: string;
  next_due_utc: string;
  daily_budget_remaining_usd: number;
}

export interface GeneratedDirectorBrief {
  brief_id: string;
  created_utc: string;
  mode: "create_original" | "remix";
  target_genre: DirectorGenre;
  title_concept: string;
  artist_inspirations: string[];
  artist_ids: string[];
  artist_combo_key: string;
  custom_influences: string[];
  originality_twist_id: string;
  originality_twist_label: string;
  originality_twist_directive: string;
  bpm: number;
  key_camelot: string;
  key_musical: string;
  swing_pct: number;
  vocal_style: VocalStyle;
  engine: string;
  engine_rationale: string;
  remix_strength: number;
  club_humanizer: true;
  club_humanize_stems: boolean;
  dj_extended_mix: boolean;
  describe_your_track_prompt: string;
  scaps_prompt: string;
  negative_prompt: string;
  human_authenticity_notes: string[];
  llm_elevated: boolean;
}

const DEFAULT_CONFIG_SEED: Omit<
  ProducerDirectorConfig,
  "next_due_utc" | "daily_budget_remaining_usd"
> = {
  id: "default",
  enabled: false,
  mode: "originals_only",
  cadence_hours: 6,
  genres: ["uk_garage", "tech_house"],
  favorite_artists: [
    "sammy_virji",
    "interplanetary_criminal",
    "overmono",
    "silva_bumpa",
    "chris_lake",
    "pawsa",
  ],
  custom_artists: [],
  preferred_engine: "auto",
  target_tracks: 2,
  max_attempts: 3,
  pass_score_threshold: 8.5,
  session_budget_cap_usd: 1.25,
  daily_budget_cap_usd: 2.0,
  club_humanize_stems: true,
  dj_extended_mix: true,
  vocal_mode: "build_hook_only",
  melodic_density: "auto",
  rights_attestation_confirmed: false,
  is_private_unreleased: false,
  custom_vibe_note: "",
  last_dispatched_utc: "",
  last_brief: {},
  today_utc: "",
  today_spent_usd: 0,
  total_sessions_dispatched: 0,
  updated_utc: "",
};

const DirectorConfigPatchSchema = z.object({
  enabled: z.boolean().optional(),
  mode: z.enum(DIRECTOR_MODES).optional(),
  cadence_hours: z.number().min(1).max(168).optional(),
  genres: z.array(z.enum(DIRECTOR_GENRES)).min(1).max(4).optional(),
  favorite_artists: z.array(z.string().trim().min(1).max(60)).max(24).optional(),
  custom_artists: z.array(z.string().trim().min(1).max(80)).max(12).optional(),
  preferred_engine: z
    .enum(["auto", "ace_step_15_xl_sft", "humaneness_jukebox_12", "ace_step_15_xl", "ace_music_v1_flash"])
    .optional(),
  target_tracks: z.number().int().min(1).max(3).optional(),
  max_attempts: z.number().int().min(1).max(5).optional(),
  pass_score_threshold: z.number().min(5.0).max(10.0).optional(),
  session_budget_cap_usd: z.number().min(0.25).max(5.0).optional(),
  daily_budget_cap_usd: z.number().min(0.25).max(10.0).optional(),
  club_humanize_stems: z.boolean().optional(),
  dj_extended_mix: z.boolean().optional(),
  vocal_mode: z.enum(VOCAL_MODES).optional(),
  melodic_density: z.enum(MELODIC_DENSITIES).optional(),
  rights_attestation_confirmed: z.boolean().optional(),
  is_private_unreleased: z.boolean().optional(),
  custom_vibe_note: z.string().max(300).optional(),
});

const DirectorBriefRequestSchema = z.object({
  target_genre: z.enum(DIRECTOR_GENRES).default("uk_garage"),
  mode: z.enum(["create_original", "remix"]).default("create_original"),
  artists: z.array(z.string().trim().min(1).max(80)).max(4).default([]),
  custom_vibe_note: z.string().max(300).default(""),
  vocal_style: z.enum(VOCAL_STYLES).optional(),
  preferred_engine: z.string().max(40).default("auto"),
  taste_traits: z.array(z.string().max(60)).max(8).default([]),
  avoid_traits: z.array(z.string().max(60)).max(8).default([]),
  use_gemini: z.boolean().default(true),
  seed_salt: z.string().max(64).optional(),
});

const DirectorRunRequestSchema = z
  .object({
    mode: z.enum(DIRECTOR_MODES).optional(),
    genres: z.array(z.enum(DIRECTOR_GENRES)).min(1).max(4).optional(),
    requested_artists: z.array(z.string().trim().min(1).max(80)).max(4).optional(),
    original_filename: z.string().max(200).optional(),
    custom_vibe_note: z.string().max(300).optional(),
    preferred_engine: z.string().max(40).optional(),
    target_tracks: z.number().int().min(1).max(3).optional(),
    max_attempts: z.number().int().min(1).max(5).optional(),
    session_budget_cap_usd: z.number().min(0.25).max(5.0).optional(),
    rights_attestation_confirmed: z.boolean().optional(),
    club_humanize_stems: z.boolean().optional(),
    dj_extended_mix: z.boolean().optional(),
    vocal_mode: z.enum(VOCAL_MODES).optional(),
    melodic_density: z.enum(MELODIC_DENSITIES).optional(),
  })
  .default({});

function safeParseJsonArray(raw: unknown, fallback: string[]): string[] {
  if (typeof raw !== "string" || !raw.trim()) return [...fallback];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.map((v) => String(v || "").trim()).filter(Boolean);
    }
  } catch {
    // ignore malformed json
  }
  return [...fallback];
}

function safeParseJsonObject(raw: unknown): Record<string, unknown> {
  if (typeof raw !== "string" || !raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // ignore malformed json
  }
  return {};
}

export function findArtistDna(query: string): ArtistDnaEntry | null {
  const norm = query.trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (!norm) return null;
  const exact = ARTIST_DNA_CATALOG.find(
    (a) => a.id === norm || a.name.toLowerCase() === query.trim().toLowerCase()
  );
  if (exact) return exact;
  return (
    ARTIST_DNA_CATALOG.find(
      (a) => a.id.includes(norm) || a.name.toLowerCase().replace(/\s+/g, "_").includes(norm)
    ) ?? null
  );
}

export function stripArtistNamesFromPrompt(text: string, extraNames: string[] = []): string {
  const names = Array.from(
    new Set([
      ...ARTIST_DNA_CATALOG.map((a) => a.name),
      ...extraNames.map((n) => n.trim()).filter((n) => n.length >= 3),
    ])
  ).sort((a, b) => b.length - a.length);

  let out = text;
  for (const name of names) {
    const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    out = out.replace(new RegExp(`\\b${escaped}\\b`, "gi"), "");
    const base = name.replace(/\s*\([^)]*\)/g, "").trim();
    if (base.length >= 4 && base.toLowerCase() !== name.toLowerCase()) {
      const baseEsc = base.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      out = out.replace(new RegExp(`\\b${baseEsc}\\b`, "gi"), "");
    }
  }
  return out
    .replace(/\s{2,}/g, " ")
    .replace(/\s+([,.;:])/g, "$1")
    .trim();
}

async function stablePickIndex(seed: string, length: number): Promise<number> {
  if (length <= 0) return 0;
  const hex = await sha256Hex(seed);
  const val = Number.parseInt(hex.slice(0, 8), 16);
  return val % length;
}

export async function generateDirectorBrief(
  params: {
    target_genre?: DirectorGenre;
    mode?: "create_original" | "remix";
    artists?: string[];
    favorite_artists?: string[];
    custom_vibe_note?: string;
    vocal_style?: VocalStyle;
    preferred_engine?: string;
    taste_traits?: string[];
    avoid_traits?: string[];
    recent_combo_key?: string;
    seed_salt?: string;
    use_gemini?: boolean;
  },
  env?: Partial<RadarEnv>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<GeneratedDirectorBrief> {
  const genre: DirectorGenre = params.target_genre ?? "uk_garage";
  const mode = params.mode ?? "create_original";
  const nowIso = new Date().toISOString();
  const salt = params.seed_salt || nowIso.slice(0, 16);

  const picked: ArtistDnaEntry[] = [];
  const customInfluences: string[] = [];

  for (const raw of params.artists ?? []) {
    const found = findArtistDna(raw);
    if (found) {
      if (!picked.some((p) => p.id === found.id)) picked.push(found);
    } else if (raw.trim()) {
      customInfluences.push(raw.trim());
    }
  }

  if (picked.length === 0) {
    const pool: ArtistDnaEntry[] = [];
    for (const fav of params.favorite_artists ?? []) {
      const found = findArtistDna(fav);
      if (found && found.genre === genre && !pool.some((p) => p.id === found.id)) {
        pool.push(found);
      }
    }
    for (const entry of ARTIST_DNA_CATALOG.filter((a) => a.genre === genre)) {
      if (!pool.some((p) => p.id === entry.id)) pool.push(entry);
    }
    const pairs: Array<[ArtistDnaEntry, ArtistDnaEntry]> = [];
    for (let i = 0; i < pool.length; i += 1) {
      for (let j = i + 1; j < pool.length; j += 1) {
        const key = [pool[i].id, pool[j].id].sort().join("+");
        if (!params.recent_combo_key || key !== params.recent_combo_key) {
          pairs.push([pool[i], pool[j]]);
        }
      }
    }
    if (pairs.length > 0) {
      const idx = await stablePickIndex(`${genre}:${salt}:pair`, pairs.length);
      picked.push(pairs[idx][0], pairs[idx][1]);
    } else if (pool.length > 0) {
      picked.push(pool[0]);
    }
  }

  const active = picked.slice(0, 2);
  const primary = active[0] ?? ARTIST_DNA_CATALOG[0];
  const secondary = active[1] ?? null;
  const comboKey = active
    .map((a) => a.id)
    .sort()
    .join("+");

  const twistIdx = await stablePickIndex(`${comboKey}:${salt}:twist`, ORIGINALITY_TWISTS.length);
  const twist = ORIGINALITY_TWISTS[twistIdx];

  const keyPool = Array.from(
    new Set([...primary.preferred_keys, ...(secondary ? secondary.preferred_keys : [])])
  );
  const keyIdx = await stablePickIndex(`${comboKey}:${salt}:key`, keyPool.length);
  const keyCamelot = keyPool[keyIdx] ?? "5A";
  const keyMusical = CAMELOT_TO_MUSICAL[keyCamelot] ?? "C minor";

  const bpm = secondary
    ? Math.round(((primary.sweet_bpm + secondary.sweet_bpm) / 2) * 10) / 10
    : primary.sweet_bpm;
  const swingPct = secondary
    ? Math.round(((primary.swing_pct + secondary.swing_pct) / 2) * 10) / 10
    : primary.swing_pct;

  const vocalStyle: VocalStyle =
    params.vocal_style ??
    (genre === "tech_house" ? "minimal_spoken" : "chopped_ukg");

  const prefEngine = (params.preferred_engine || "auto").trim().toLowerCase();
  const engine =
    prefEngine && prefEngine !== "auto" ? prefEngine : "ace_step_15_xl_sft";
  const engineRationale =
    engine === "ace_step_15_xl_sft"
      ? "ACE-Step 1.5 XL-SFT (50-step CFG + APG) selected for lowest AI hi-hat shimmer and real studio transient punch."
      : engine === "humaneness_jukebox_12"
        ? "LAION Humaneness-Jukebox 1.2 (MixGRPO + DPO) selected for organic human pocket and warm drums."
        : `Engine ${engine} selected per Producer Director preference.`;

  const drumLayer = secondary
    ? `${primary.drum_dna}; fused with ${secondary.drum_dna}`
    : primary.drum_dna;
  const bassLayer = secondary
    ? `${primary.bass_dna}; Drop 2 evolves into ${secondary.bass_dna}`
    : primary.bass_dna;
  const chordLayer =
    secondary && secondary.chord_synth_dna !== primary.chord_synth_dna
      ? `${primary.chord_synth_dna} paired with ${secondary.chord_synth_dna}`
      : primary.chord_synth_dna;

  const parts: string[] = [
    `Authentic club ${genre.replace(/_/g, " ")} white-label record at ${bpm} BPM in ${keyMusical} (${keyCamelot}), ${swingPct}% unquantized human swing.`,
  ];
  if (params.custom_vibe_note?.trim()) {
    parts.push(`Producer Direction: ${params.custom_vibe_note.trim().slice(0, 180)}.`);
  }
  parts.push(
    `Drums: ${drumLayer}.`,
    `Bass: ${bassLayer}.`,
    `Chords & Hook: ${chordLayer}.`,
    `Vocals: ${VOCAL_DIRECTIVES[vocalStyle]}.`,
    `Originality Twist: ${twist.directive}.`,
    `Mix & Feel: ${primary.mix_texture}; strict mono sub <120 Hz, warm analog bus saturation, crisp dry transients.`
  );
  if (params.taste_traits && params.taste_traits.length > 0) {
    parts.push(`Learned Taste Focus: ${params.taste_traits.slice(0, 5).join(", ")}.`);
  }

  let describePrompt = stripArtistNamesFromPrompt(parts.join(" "), customInfluences).slice(0, 560);
  let llmElevated = false;

  const geminiKey = (env?.GEMINI_API_KEY || "").trim();
  if (params.use_gemini !== false && geminiKey) {
    const fetchFn = deps.fetchImpl ?? fetch;
    try {
      const gemRes = await fetchFn(
        `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_BRIEF_MODEL}:generateContent?key=${encodeURIComponent(
          geminiKey
        )}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            contents: [
              {
                role: "user",
                parts: [
                  {
                    text:
                      "You are an elite London & Ibiza club music executive producer writing a vivid, " +
                      "concise 1-paragraph neural audio prompt (<= 460 chars) that sounds 100% HUMAN-MADE " +
                      "like a club vinyl dubplate. Include exact drum micro-timing, analog bass texture, " +
                      "chord voicing, call-and-response hook, negative space, and Drop 1 -> Breakdown -> Drop 2 contrast. " +
                      "NEVER mention any real artist name, song title, or record label. Return ONLY the refined paragraph.\n\n" +
                      `Draft blueprint: ${describePrompt}`,
                  },
                ],
              },
            ],
            generationConfig: {
              maxOutputTokens: 240,
            },
          }),
        }
      );
      if (gemRes.ok) {
        const gemJson = (await gemRes.json()) as {
          candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
        };
        const candidateText =
          gemJson.candidates?.[0]?.content?.parts
            ?.map((p) => p.text || "")
            .join(" ")
            .trim() || "";
        const cleaned = stripArtistNamesFromPrompt(candidateText, customInfluences).slice(0, 520);
        if (cleaned.length >= 60) {
          describePrompt = cleaned;
          llmElevated = true;
        }
      }
    } catch {
      // Fail-soft to deterministic music-theory prompt
    }
  }

  const avoidList = Array.from(
    new Set([
      ...(params.avoid_traits ?? []).map((t) => t.trim()).filter(Boolean),
      "metallic hi-hat sheen",
      "sterile quantized robot drums",
      "muddy 300Hz low-mid buildup",
      "vocal bleed",
    ])
  );
  const negativePrompt = `${GLOBAL_ANTI_AI_NEGATIVE_PROMPT}${
    params.avoid_traits?.length ? `, ${params.avoid_traits.slice(0, 4).join(", ")}` : ""
  }`;

  const scapsPrompt = stripArtistNamesFromPrompt(
    [
      `[GLOBAL_METADATA] ${describePrompt} Avoid: ${avoidList.join(", ")}.`,
      `[VOCAL_DETAILS] ${VOCAL_DIRECTIVES[vocalStyle]}.`,
      `[SECTION_ARRANGEMENT_EVOLUTION] ${primary.arrangement_arc}. ${twist.directive}.`,
    ].join("\n"),
    customInfluences
  );

  const briefHash = await sha256Hex(`${nowIso}:${comboKey}:${keyCamelot}:${salt}`);
  const inspNames = active.map((a) => a.name);

  return {
    brief_id: `dir-${briefHash.slice(0, 12)}`,
    created_utc: nowIso,
    mode,
    target_genre: genre,
    title_concept: `${genre.replace(/_/g, " ").toUpperCase()} · ${inspNames.join(" × ")} DNA (${keyCamelot} · ${bpm} BPM)`,
    artist_inspirations: inspNames,
    artist_ids: active.map((a) => a.id),
    artist_combo_key: comboKey,
    custom_influences: customInfluences,
    originality_twist_id: twist.id,
    originality_twist_label: twist.label,
    originality_twist_directive: twist.directive,
    bpm,
    key_camelot: keyCamelot,
    key_musical: keyMusical,
    swing_pct: swingPct,
    vocal_style: vocalStyle,
    engine,
    engine_rationale: engineRationale,
    remix_strength: mode === "remix" ? 0.72 : 0.68,
    club_humanizer: true,
    club_humanize_stems: true,
    dj_extended_mix: true,
    describe_your_track_prompt: describePrompt,
    scaps_prompt: scapsPrompt,
    negative_prompt: negativePrompt,
    human_authenticity_notes: [
      engineRationale,
      "4-Stem Meta Stem Fission Club Humanizer ON: real kick sidechain ducking, 6–14 kHz shimmer tame, analog warmth >130 Hz.",
      "16-Bar Beat-Locked DJ Extended Club Mix ON: club intro/outro + 5 exact Serato hotcues.",
      `Originality Guard: ${twist.label} (zero artist names leaked into synth prompt).`,
    ],
    llm_elevated: llmElevated,
  };
}

interface RawDirectorRow {
  id: string;
  enabled: number;
  mode: string;
  cadence_hours: number;
  genres_json: string;
  favorite_artists_json: string;
  custom_artists_json: string;
  preferred_engine: string;
  target_tracks: number;
  max_attempts: number;
  pass_score_threshold: number;
  session_budget_cap_usd: number;
  daily_budget_cap_usd: number;
  club_humanize_stems: number;
  dj_extended_mix: number;
  rights_attestation_confirmed: number;
  is_private_unreleased: number;
  custom_vibe_note: string;
  last_dispatched_utc: string;
  last_brief_json: string;
  today_utc: string;
  today_spent_usd: number;
  total_sessions_dispatched: number;
  updated_utc: string;
}

function hydrateDirectorConfig(row: RawDirectorRow | null, nowDate: Date = new Date()): ProducerDirectorConfig {
  const today = utcDayKey(nowDate);
  const enabled = row ? Number(row.enabled) === 1 : DEFAULT_CONFIG_SEED.enabled;
  const modeRaw = (row?.mode || DEFAULT_CONFIG_SEED.mode) as DirectorMode;
  const mode: DirectorMode = DIRECTOR_MODES.includes(modeRaw) ? modeRaw : "originals_only";
  const cadenceHours = Math.max(1, Math.min(168, Number(row?.cadence_hours ?? DEFAULT_CONFIG_SEED.cadence_hours)));
  const genres = safeParseJsonArray(row?.genres_json, DEFAULT_CONFIG_SEED.genres).filter(
    (g): g is DirectorGenre => (DIRECTOR_GENRES as readonly string[]).includes(g)
  );
  const effectiveGenres: DirectorGenre[] = genres.length > 0 ? genres : ["uk_garage", "tech_house"];
  const favoriteArtists = safeParseJsonArray(
    row?.favorite_artists_json,
    DEFAULT_CONFIG_SEED.favorite_artists
  );
  const customArtists = safeParseJsonArray(row?.custom_artists_json, []);
  const rowDay = String(row?.today_utc || "");
  const todaySpent = rowDay === today ? Math.max(0, Number(row?.today_spent_usd ?? 0)) : 0;
  const dailyCap = Math.max(0.25, Number(row?.daily_budget_cap_usd ?? DEFAULT_CONFIG_SEED.daily_budget_cap_usd));
  const lastDispatched = String(row?.last_dispatched_utc || "");

  let nextDueUtc = "";
  if (enabled) {
    if (!lastDispatched) {
      nextDueUtc = nowDate.toISOString();
    } else {
      const lastMs = Date.parse(lastDispatched);
      if (Number.isFinite(lastMs)) {
        nextDueUtc = new Date(lastMs + cadenceHours * 3600 * 1000).toISOString();
      }
    }
  }

  const lastBrief = safeParseJsonObject(row?.last_brief_json);
  const rawPrefs =
    lastBrief._hit_dna_prefs && typeof lastBrief._hit_dna_prefs === "object"
      ? (lastBrief._hit_dna_prefs as Record<string, unknown>)
      : {};
  const vocalModeRaw = String(rawPrefs.vocal_mode || DEFAULT_CONFIG_SEED.vocal_mode) as VocalMode;
  const vocalMode: VocalMode = (VOCAL_MODES as readonly string[]).includes(vocalModeRaw)
    ? vocalModeRaw
    : DEFAULT_CONFIG_SEED.vocal_mode;
  const densityRaw = String(
    rawPrefs.melodic_density || DEFAULT_CONFIG_SEED.melodic_density
  ) as MelodicDensity;
  const melodicDensity: MelodicDensity = (MELODIC_DENSITIES as readonly string[]).includes(
    densityRaw
  )
    ? densityRaw
    : DEFAULT_CONFIG_SEED.melodic_density;

  return {
    id: "default",
    enabled,
    mode,
    cadence_hours: cadenceHours,
    genres: effectiveGenres,
    favorite_artists: favoriteArtists,
    custom_artists: customArtists,
    preferred_engine: String(row?.preferred_engine || "auto"),
    target_tracks: Math.max(1, Math.min(3, Number(row?.target_tracks ?? 2))),
    max_attempts: Math.max(1, Math.min(5, Number(row?.max_attempts ?? 3))),
    pass_score_threshold: Math.max(5, Math.min(10, Number(row?.pass_score_threshold ?? 8.5))),
    session_budget_cap_usd: Math.max(0.25, Math.min(5, Number(row?.session_budget_cap_usd ?? 1.25))),
    daily_budget_cap_usd: dailyCap,
    club_humanize_stems: row ? Number(row.club_humanize_stems) === 1 : true,
    dj_extended_mix: row ? Number(row.dj_extended_mix) === 1 : true,
    vocal_mode: vocalMode,
    melodic_density: melodicDensity,
    rights_attestation_confirmed: row ? Number(row.rights_attestation_confirmed) === 1 : false,
    is_private_unreleased: row ? Number(row.is_private_unreleased) === 1 : false,
    custom_vibe_note: String(row?.custom_vibe_note || ""),
    last_dispatched_utc: lastDispatched,
    last_brief: lastBrief,
    today_utc: today,
    today_spent_usd: Math.round(todaySpent * 100) / 100,
    total_sessions_dispatched: Math.max(0, Number(row?.total_sessions_dispatched ?? 0)),
    updated_utc: String(row?.updated_utc || ""),
    next_due_utc: nextDueUtc,
    daily_budget_remaining_usd: Math.max(0, Math.round((dailyCap - todaySpent) * 100) / 100),
  };
}

export async function loadDirectorConfig(
  db: D1Database,
  nowDate: Date = new Date()
): Promise<ProducerDirectorConfig> {
  try {
    const row = await db
      .prepare("SELECT * FROM producer_director_config WHERE id = 'default'")
      .first<RawDirectorRow>();
    return hydrateDirectorConfig(row, nowDate);
  } catch {
    return hydrateDirectorConfig(null, nowDate);
  }
}

export async function saveDirectorConfig(
  db: D1Database,
  patch: Partial<ProducerDirectorConfig>,
  nowDate: Date = new Date()
): Promise<ProducerDirectorConfig> {
  const current = await loadDirectorConfig(db, nowDate);
  const nextVocalMode = patch.vocal_mode ?? current.vocal_mode;
  const nextMelodicDensity = patch.melodic_density ?? current.melodic_density;
  const mergedLastBrief: Record<string, unknown> = {
    ...(patch.last_brief ?? current.last_brief ?? {}),
    _hit_dna_prefs: {
      vocal_mode: nextVocalMode,
      melodic_density: nextMelodicDensity,
    },
  };
  const merged: ProducerDirectorConfig = {
    ...current,
    ...patch,
    vocal_mode: nextVocalMode,
    melodic_density: nextMelodicDensity,
    last_brief: mergedLastBrief,
    updated_utc: nowDate.toISOString(),
  };

  await db
    .prepare(
      `INSERT OR REPLACE INTO producer_director_config (
        id, enabled, mode, cadence_hours, genres_json, favorite_artists_json, custom_artists_json,
        preferred_engine, target_tracks, max_attempts, pass_score_threshold,
        session_budget_cap_usd, daily_budget_cap_usd, club_humanize_stems, dj_extended_mix,
        rights_attestation_confirmed, is_private_unreleased, custom_vibe_note,
        last_dispatched_utc, last_brief_json, today_utc, today_spent_usd,
        total_sessions_dispatched, updated_utc
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(
      "default",
      merged.enabled ? 1 : 0,
      merged.mode,
      merged.cadence_hours,
      JSON.stringify(merged.genres),
      JSON.stringify(merged.favorite_artists),
      JSON.stringify(merged.custom_artists),
      merged.preferred_engine,
      merged.target_tracks,
      merged.max_attempts,
      merged.pass_score_threshold,
      merged.session_budget_cap_usd,
      merged.daily_budget_cap_usd,
      merged.club_humanize_stems ? 1 : 0,
      merged.dj_extended_mix ? 1 : 0,
      merged.rights_attestation_confirmed ? 1 : 0,
      merged.is_private_unreleased ? 1 : 0,
      merged.custom_vibe_note,
      merged.last_dispatched_utc,
      JSON.stringify(merged.last_brief || {}),
      merged.today_utc || utcDayKey(nowDate),
      merged.today_spent_usd,
      merged.total_sessions_dispatched,
      merged.updated_utc
    )
    .run();

  return loadDirectorConfig(db, nowDate);
}

function githubApiHeaders(token: string): Record<string, string> {
  return {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "booly-audio-director-worker/1.0",
  };
}

async function hasActiveAutopilotWorkflowRun(
  env: RadarEnv,
  fetchFn: typeof fetch
): Promise<boolean> {
  const token = (env.GITHUB_TOKEN || "").trim();
  if (!token) return false;
  const repo = (env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO;
  for (const status of ["in_progress", "queued"]) {
    try {
      const res = await fetchFn(
        `https://api.github.com/repos/${repo}/actions/workflows/autopilot_session.yml/runs?status=${status}&per_page=3`,
        { headers: githubApiHeaders(token) }
      );
      if (res.ok) {
        const data = (await res.json()) as { workflow_runs?: unknown[] };
        if (Array.isArray(data.workflow_runs) && data.workflow_runs.length > 0) {
          return true;
        }
      }
    } catch {
      // Fail-open on transient lookup error only if explicitly checked elsewhere
    }
  }
  return false;
}

export async function dispatchDirectorSessionToGitHub(
  env: RadarEnv,
  cfg: ProducerDirectorConfig,
  options: {
    requested_artists?: string[];
    original_filename?: string;
    custom_vibe_note?: string;
    trigger?: "cron" | "studio" | "telegram";
    nowDate?: Date;
    fetchImpl?: typeof fetch;
  } = {}
): Promise<{
  ok: boolean;
  status: number;
  error?: string;
  brief?: GeneratedDirectorBrief;
  updatedConfig?: ProducerDirectorConfig;
}> {
  const fetchFn = options.fetchImpl ?? fetch;
  const ghToken = (env.GITHUB_TOKEN || "").trim();
  if (!ghToken) {
    return { ok: false, status: 503, error: "Server GITHUB_TOKEN is not configured." };
  }
  if (!cfg.rights_attestation_confirmed) {
    return {
      ok: false,
      status: 400,
      error: "Rights attestation must be confirmed before running Autonomous Producer Director.",
    };
  }

  const nowDate = options.nowDate ?? new Date();
  const nextGenre = cfg.genres[cfg.total_sessions_dispatched % cfg.genres.length] ?? "uk_garage";
  const lastCombo = String(cfg.last_brief?.artist_combo_key || "");
  const brief = await generateDirectorBrief(
    {
      target_genre: nextGenre,
      mode: cfg.mode === "remixes_only" ? "remix" : "create_original",
      artists: options.requested_artists ?? [],
      favorite_artists: cfg.favorite_artists,
      custom_vibe_note: options.custom_vibe_note ?? cfg.custom_vibe_note,
      preferred_engine: cfg.preferred_engine,
      recent_combo_key: lastCombo,
      seed_salt: `${nowDate.toISOString()}:${cfg.total_sessions_dispatched}`,
      use_gemini: true,
    },
    env,
    { fetchImpl: fetchFn }
  );

  const repo = (env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO;
  const payload = {
    event_type: "audio-swarm-director",
    client_payload: {
      job: {
        mode: cfg.mode,
        genres: cfg.genres.join(","),
        favorite_artists: [...cfg.favorite_artists, ...cfg.custom_artists].join(","),
        requested_artists: (options.requested_artists && options.requested_artists.length > 0
          ? options.requested_artists
          : brief.artist_ids
        ).join(","),
        original_filename: options.original_filename || "",
        custom_vibe_note: options.custom_vibe_note ?? cfg.custom_vibe_note,
        preferred_engine: cfg.preferred_engine,
        target_tracks: String(cfg.target_tracks),
        max_attempts: String(cfg.max_attempts),
        pass_score_threshold: cfg.pass_score_threshold.toFixed(1),
        session_budget_cap_usd: cfg.session_budget_cap_usd.toFixed(2),
        strict_neural: "true",
        rights_attestation_confirmed: "true",
        is_private_unreleased: cfg.is_private_unreleased ? "true" : "false",
        club_humanize_stems: cfg.club_humanize_stems ? "true" : "false",
        dj_extended_mix: cfg.dj_extended_mix ? "true" : "false",
        vocal_mode: cfg.vocal_mode || "build_hook_only",
        melodic_density: cfg.melodic_density || "auto",
        trigger_source: options.trigger ?? "studio",
      },
    },
  };

  const res = await fetchFn(`https://api.github.com/repos/${repo}/dispatches`, {
    method: "POST",
    headers: {
      ...githubApiHeaders(ghToken),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const errText = await res.text();
    return {
      ok: false,
      status: res.status >= 400 && res.status < 600 ? res.status : 502,
      error: `GitHub dispatch HTTP ${res.status}: ${errText || res.statusText}`,
    };
  }

  const updatedConfig = await saveDirectorConfig(
    env.RADAR_DB,
    {
      last_dispatched_utc: nowDate.toISOString(),
      last_brief: brief as unknown as Record<string, unknown>,
      today_utc: utcDayKey(nowDate),
      today_spent_usd: Math.round((cfg.today_spent_usd + cfg.session_budget_cap_usd) * 100) / 100,
      total_sessions_dispatched: cfg.total_sessions_dispatched + 1,
    },
    nowDate
  );

  return { ok: true, status: 202, brief, updatedConfig };
}

export interface DirectorCronTickSummary {
  action:
    | "skipped_disabled"
    | "skipped_rights_unconfirmed"
    | "skipped_no_github_token"
    | "skipped_cadence"
    | "skipped_daily_budget"
    | "skipped_already_running"
    | "dispatched"
    | "dispatch_error";
  detail: string;
  brief_id?: string;
}

/**
 * Runs inside the Cloudflare Workers 5-minute cron alongside `runRadarCronTick`.
 * Keeps 100% of scheduling on Cloudflare Free Tier (ZERO GitHub Actions `schedule:` triggers).
 */
export async function runProducerDirectorTick(
  env: RadarEnv,
  deps: {
    fetchImpl?: typeof fetch;
    nowDate?: Date;
    notifyTelegram?: (text: string) => Promise<void>;
  } = {}
): Promise<DirectorCronTickSummary> {
  const nowDate = deps.nowDate ?? new Date();
  const fetchFn = deps.fetchImpl ?? fetch;
  const cfg = await loadDirectorConfig(env.RADAR_DB, nowDate);

  if (!cfg.enabled) {
    return { action: "skipped_disabled", detail: "Continuous Producer Director is paused." };
  }
  if (!cfg.rights_attestation_confirmed) {
    return {
      action: "skipped_rights_unconfirmed",
      detail: "Rights attestation must be enabled before autonomous dispatch.",
    };
  }
  if (!(env.GITHUB_TOKEN || "").trim()) {
    return { action: "skipped_no_github_token", detail: "Missing GITHUB_TOKEN secret." };
  }

  if (cfg.last_dispatched_utc) {
    const lastMs = Date.parse(cfg.last_dispatched_utc);
    const cadenceMs = cfg.cadence_hours * 3600 * 1000;
    if (Number.isFinite(lastMs) && nowDate.getTime() - lastMs < cadenceMs) {
      return {
        action: "skipped_cadence",
        detail: `Next autonomous session due at ${cfg.next_due_utc}.`,
      };
    }
  }

  if (cfg.today_spent_usd + cfg.session_budget_cap_usd > cfg.daily_budget_cap_usd + 1e-9) {
    return {
      action: "skipped_daily_budget",
      detail: `Daily budget cap reached ($${cfg.today_spent_usd.toFixed(2)} / $${cfg.daily_budget_cap_usd.toFixed(2)}).`,
    };
  }

  if (await hasActiveAutopilotWorkflowRun(env, fetchFn)) {
    return {
      action: "skipped_already_running",
      detail: "An Autopilot/Director session is already queued or running on GitHub Actions.",
    };
  }

  const dispatchRes = await dispatchDirectorSessionToGitHub(env, cfg, {
    trigger: "cron",
    nowDate,
    fetchImpl: fetchFn,
  });

  if (!dispatchRes.ok || !dispatchRes.brief) {
    return {
      action: "dispatch_error",
      detail: dispatchRes.error || "Failed to dispatch Director session.",
    };
  }

  if (deps.notifyTelegram) {
    await deps.notifyTelegram(
      `🎛️ Autonomous Producer Director started a new session!\n` +
        `Concept: ${dispatchRes.brief.title_concept}\n` +
        `Engine: ${dispatchRes.brief.engine} (Club Humanizer + 16-Bar DJ Mix ON)\n` +
        `Twist: ${dispatchRes.brief.originality_twist_label}\n` +
        `Session Cap: $${cfg.session_budget_cap_usd.toFixed(2)} (Today: $${(
          dispatchRes.updatedConfig?.today_spent_usd ?? cfg.session_budget_cap_usd
        ).toFixed(2)} / $${cfg.daily_budget_cap_usd.toFixed(2)})`
    );
  }

  return {
    action: "dispatched",
    detail: `Dispatched ${dispatchRes.brief.title_concept}`,
    brief_id: dispatchRes.brief.brief_id,
  };
}

// ============================================================================
// HTTP Route Handlers for Hono Worker
// ============================================================================

export function handleDirectorCatalog(c: Context<{ Bindings: RadarEnv }>): Response {
  return c.json({
    catalog_version: "2026.12",
    genres: DIRECTOR_GENRES,
    artists: ARTIST_DNA_CATALOG,
    originality_twists: ORIGINALITY_TWISTS,
    anti_ai_negative_prompt: GLOBAL_ANTI_AI_NEGATIVE_PROMPT,
  });
}

export async function handleDirectorGetConfig(c: Context<{ Bindings: RadarEnv }>): Promise<Response> {
  const cfg = await loadDirectorConfig(c.env.RADAR_DB);
  return c.json({ ok: true, config: cfg });
}

export async function handleDirectorPutConfig(c: Context<{ Bindings: RadarEnv }>): Promise<Response> {
  let rawBody: unknown;
  try {
    rawBody = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON body" }, 400);
  }
  const parsed = DirectorConfigPatchSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json(
      { error: "Invalid Director config", details: parsed.error.flatten().fieldErrors },
      400
    );
  }
  const saved = await saveDirectorConfig(c.env.RADAR_DB, parsed.data);
  return c.json({ ok: true, config: saved });
}

export async function handleDirectorBrief(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  let rawBody: unknown;
  try {
    rawBody = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON body" }, 400);
  }
  const parsed = DirectorBriefRequestSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json(
      { error: "Invalid brief request", details: parsed.error.flatten().fieldErrors },
      400
    );
  }
  const savedCfg = await loadDirectorConfig(c.env.RADAR_DB);
  const brief = await generateDirectorBrief(
    {
      ...parsed.data,
      favorite_artists: savedCfg.favorite_artists,
      recent_combo_key: String(savedCfg.last_brief?.artist_combo_key || ""),
    },
    c.env,
    deps
  );
  return c.json({ ok: true, brief });
}

export async function handleDirectorRunNow(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  let rawBody: unknown = {};
  try {
    rawBody = await c.req.json();
  } catch {
    rawBody = {};
  }
  const parsed = DirectorRunRequestSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json(
      { error: "Invalid Director run request", details: parsed.error.flatten().fieldErrors },
      400
    );
  }

  const currentCfg = await loadDirectorConfig(c.env.RADAR_DB);
  const effectiveCfg: ProducerDirectorConfig = {
    ...currentCfg,
    mode: parsed.data.mode ?? currentCfg.mode,
    genres: parsed.data.genres ?? currentCfg.genres,
    preferred_engine: parsed.data.preferred_engine ?? currentCfg.preferred_engine,
    target_tracks: parsed.data.target_tracks ?? currentCfg.target_tracks,
    max_attempts: parsed.data.max_attempts ?? currentCfg.max_attempts,
    session_budget_cap_usd:
      parsed.data.session_budget_cap_usd ?? currentCfg.session_budget_cap_usd,
    rights_attestation_confirmed:
      parsed.data.rights_attestation_confirmed ?? currentCfg.rights_attestation_confirmed,
    club_humanize_stems: parsed.data.club_humanize_stems ?? currentCfg.club_humanize_stems,
    dj_extended_mix: parsed.data.dj_extended_mix ?? currentCfg.dj_extended_mix,
    vocal_mode: parsed.data.vocal_mode ?? currentCfg.vocal_mode,
    melodic_density: parsed.data.melodic_density ?? currentCfg.melodic_density,
  };

  const result = await dispatchDirectorSessionToGitHub(c.env, effectiveCfg, {
    requested_artists: parsed.data.requested_artists,
    original_filename: parsed.data.original_filename,
    custom_vibe_note: parsed.data.custom_vibe_note,
    trigger: "studio",
    fetchImpl: deps.fetchImpl,
  });

  if (!result.ok) {
    return c.json({ error: result.error }, result.status as 400);
  }
  return c.json(
    {
      ok: true,
      event_type: "audio-swarm-director",
      brief: result.brief,
      config: result.updatedConfig,
    },
    202
  );
}
