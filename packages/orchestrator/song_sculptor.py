"""Live Song Sculptor & Iterative Producer Tuning Engine (Wave 29).

Turns Audio-swarm from one-shot fire-and-forget generation into a true human studio workflow:
producers often start from a rough sound, lyric snippet, or an almost-there generated take
and iteratively sculpt THAT SAME SONG (`v1 -> v2 -> v3`) until it hits like a finished record.

Supports 5 non-destructive producer sculpting workflows:
1. `stem_rebalance_only` (FAST ~90s, zero re-synthesis): locks the exact song and applies
   live 4-stem fader tuning (`drums`, `bass`, `vocals`, `other`), extra bass punch, and
   tempo-synced dub space before re-mastering.
2. `evolve_identity`: low-strength (`0.38-0.52`) audio-conditioned evolution preserving the
   track's core groove/hook while steering vibe/energy via plain-English producer notes.
3. `redo_drop2_surgical`: keeps Intro + Drop 1 untouched and surgically regenerates from
   the track's Drop 2 / Breakdown timestamp (`retake_at_sec`) with heavier energy.
4. `keep_vocal_new_beat`: extracts the vocal/hook from your draft or rough recording and
   rebuilds a 100% brand-new key-matched club instrumental underneath (`remix_from_scratch`).
5. `overdub_layer_mrt3`: keeps your track intact and overdubs a live Magenta RT3 bass,
   percussion, groove, or synth layer on top.

Pure Python ($0 extra GPU cost; persists secret-free lineage in `docs/song_versions.json`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

SculptAction = Literal[
    "stem_rebalance_only",
    "evolve_identity",
    "redo_drop2_surgical",
    "keep_vocal_new_beat",
    "keep_vocal_complete_xl",
    "micro_variation_seed",
    "overdub_layer_mrt3",
]

VALID_SCULPT_ACTIONS: tuple[SculptAction, ...] = (
    "stem_rebalance_only",
    "evolve_identity",
    "redo_drop2_surgical",
    "keep_vocal_new_beat",
    "keep_vocal_complete_xl",
    "micro_variation_seed",
    "overdub_layer_mrt3",
)

STEM_ROLES: tuple[str, ...] = ("drums", "bass", "vocals", "other")
DEFAULT_SONG_VERSIONS_PATH = Path("docs/song_versions.json")
MAX_STORED_SONG_VERSIONS = 60


def normalize_sculpt_action(raw: str | None) -> SculptAction | None:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned or cleaned in ("none", "off", "false"):
        return None
    aliases: dict[str, SculptAction] = {
        "stem_rebalance_only": "stem_rebalance_only",
        "stem_tune": "stem_rebalance_only",
        "mix_tune": "stem_rebalance_only",
        "instant_mix": "stem_rebalance_only",
        "evolve_identity": "evolve_identity",
        "evolve": "evolve_identity",
        "tune_vibe": "evolve_identity",
        "redo_drop2_surgical": "redo_drop2_surgical",
        "redo_drop2": "redo_drop2_surgical",
        "surgical_drop2": "redo_drop2_surgical",
        "keep_vocal_new_beat": "keep_vocal_new_beat",
        "keep_vocal": "keep_vocal_new_beat",
        "new_beat": "keep_vocal_new_beat",
        "keep_vocal_complete_xl": "keep_vocal_complete_xl",
        "complete_xl": "keep_vocal_complete_xl",
        "vocal_complete": "keep_vocal_complete_xl",
        "micro_variation_seed": "micro_variation_seed",
        "micro_variation": "micro_variation_seed",
        "same_hook_fresh_drop": "micro_variation_seed",
        "overdub_layer_mrt3": "overdub_layer_mrt3",
        "overdub": "overdub_layer_mrt3",
        "mrt3_overdub": "overdub_layer_mrt3",
    }
    return aliases.get(cleaned)


def clamp_stem_gain_db(value: float | int | str | None) -> float:
    if value is None or str(value).strip() == "":
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return round(max(-9.0, min(6.0, parsed)), 2)


def parse_stem_gains_db(raw: Any) -> dict[str, float]:
    """Normalize user stem fader overrides into `{'drums': ..., 'bass': ..., ...}`."""
    gains: dict[str, float] = {role: 0.0 for role in STEM_ROLES}
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    if isinstance(raw, Mapping):
        for role in STEM_ROLES:
            if role in raw:
                gains[role] = clamp_stem_gain_db(raw[role])
    return gains


@dataclass(frozen=True)
class SongSculptPlan:
    """Compiled producer tuning plan derived from plain-English note + faders + sculpt mode."""

    sculpt_action: SculptAction
    parent_job_id: str = ""
    parent_filename: str = ""
    source_drive_file_id: str = ""
    sculpt_note: str = ""
    stem_gains_db: dict[str, float] = field(
        default_factory=lambda: {role: 0.0 for role in STEM_ROLES}
    )
    extra_bass_punch: bool = False
    extra_dub_space: bool = False
    skip_neural_synth: bool = False
    resolved_remix_strength: float = 0.45
    resolved_retake_at_sec: float | None = None
    resolved_remix_from_scratch: bool = False
    resolved_engine_override: str | None = None
    resolved_mrt3_role: str | None = None
    resolved_melodic_density: str | None = None
    resolved_retake_variance: float | None = None
    resolved_complete_from_vocal: bool = False
    compiled_prompt_delta: str = ""

    def has_nonzero_stem_gains(self) -> bool:
        return any(abs(v) >= 0.05 for v in self.stem_gains_db.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "sculpt_action": self.sculpt_action,
            "parent_job_id": self.parent_job_id,
            "parent_filename": self.parent_filename,
            "source_drive_file_id": self.source_drive_file_id,
            "sculpt_note": self.sculpt_note,
            "stem_gains_db": dict(self.stem_gains_db),
            "extra_bass_punch": bool(self.extra_bass_punch),
            "extra_dub_space": bool(self.extra_dub_space),
            "skip_neural_synth": bool(self.skip_neural_synth),
            "resolved_remix_strength": round(self.resolved_remix_strength, 3),
            "resolved_retake_at_sec": self.resolved_retake_at_sec,
            "resolved_remix_from_scratch": bool(self.resolved_remix_from_scratch),
            "resolved_engine_override": self.resolved_engine_override,
            "resolved_mrt3_role": self.resolved_mrt3_role,
            "resolved_melodic_density": self.resolved_melodic_density,
            "resolved_retake_variance": self.resolved_retake_variance,
            "resolved_complete_from_vocal": bool(self.resolved_complete_from_vocal),
            "compiled_prompt_delta": self.compiled_prompt_delta,
        }


def _infer_sculpt_action_from_note(note: str) -> SculptAction:
    low = (note or "").lower()
    if any(
        k in low
        for k in (
            "keep vocal",
            "new beat",
            "rebuild beat",
            "from scratch",
            "different beat",
            "just the lyrics",
            "just the vocal",
        )
    ):
        return "keep_vocal_new_beat"
    if any(
        k in low
        for k in (
            "redo drop 2",
            "fix drop 2",
            "drop 2 harder",
            "keep intro",
            "second drop",
            "after breakdown",
        )
    ):
        return "redo_drop2_surgical"
    if any(
        k in low
        for k in (
            "overdub",
            "layer a new",
            "add a new bass layer",
            "add percussion layer",
            "mrt3",
        )
    ):
        return "overdub_layer_mrt3"
    if any(
        k in low
        for k in (
            "just mix",
            "only mix",
            "keep the exact song",
            "stem balance",
            "turn up the bass",
            "turn down the synth",
            "turn down the pads",
            "louder drums",
        )
    ):
        return "stem_rebalance_only"
    return "evolve_identity"


def compile_sculpt_plan(
    *,
    sculpt_action: str | None = None,
    sculpt_note: str = "",
    parent_job_id: str = "",
    parent_filename: str = "",
    source_drive_file_id: str = "",
    stem_gains_db: Mapping[str, float] | str | None = None,
    extra_bass_punch: bool = False,
    extra_dub_space: bool = False,
    parent_drop2_sec: float | None = None,
    parent_duration_sec: float | None = None,
    explicit_retake_sec: float | None = None,
) -> SongSculptPlan:
    """Translate a plain-English producer tuning note + faders into an actionable sculpt plan."""
    note_clean = " ".join((sculpt_note or "").strip().split())
    low = note_clean.lower()

    resolved_action = normalize_sculpt_action(sculpt_action) or _infer_sculpt_action_from_note(
        note_clean
    )
    gains = parse_stem_gains_db(stem_gains_db)
    bass_punch = bool(extra_bass_punch)
    dub_space = bool(extra_dub_space)
    density_override: str | None = None
    prompt_fragments: list[str] = []

    # Plain-English producer intuition -> automatic mix/arrangement adjustments
    if any(
        k in low
        for k in (
            "more bass",
            "heavier bass",
            "dirtier bass",
            "louder bass",
            "bigger sub",
            "punchier bass",
            "bassline harder",
        )
    ) or (
        ("bass" in low or "sub" in low)
        and any(w in low for w in ("dirtier", "heavier", "harder", "punchier", "louder", "bigger"))
    ):
        if gains["bass"] == 0.0:
            gains["bass"] = 2.5
        bass_punch = True
        prompt_fragments.append(
            "heavier prominent bouncy pitch-bent mono sub-bass hook sitting upfront in the mix"
        )

    if any(
        k in low
        for k in (
            "less synth",
            "strip pads",
            "cut pads",
            "fewer chords",
            "less melodic",
            "darker",
            "rawer",
            "more minimal",
            "strip back",
        )
    ):
        if gains["other"] == 0.0:
            gains["other"] = -3.2
        density_override = "percussive_raw"
        prompt_fragments.append(
            "darker rawer minimal club groove, strip lush pads, "
            "open negative space around drums and sub"
        )

    if any(
        k in low
        for k in (
            "punchier drums",
            "harder drums",
            "louder kick",
            "snappier hats",
            "more groove",
            "harder kick",
        )
    ):
        if gains["drums"] == 0.0:
            gains["drums"] = 2.0
        prompt_fragments.append(
            "harder chest-thumping analog 909 kick and crisp swung rimshot/hi-hat pocket"
        )

    if any(k in low for k in ("louder vocal", "more vocal", "vocal upfront", "bring vocal up")):
        if gains["vocals"] == 0.0:
            gains["vocals"] = 2.2
        prompt_fragments.append("crystal-clear upfront vocal hook sitting cleanly in open pocket")
    elif any(
        k in low for k in ("less vocal", "quieter vocal", "more dub", "dubby", "instrumental dub")
    ):
        if gains["vocals"] == 0.0:
            gains["vocals"] = -3.5
        dub_space = True
        prompt_fragments.append("dubbed-out spacious vocal echo throws with deep rolling groove")

    if any(k in low for k in ("dub delay", "dub echo", "more space", "wider", "3d space")):
        dub_space = True
        prompt_fragments.append("spacious tempo-synced stereo dub delay tails on stabs and chops")

    # Resolve action-specific execution parameters
    skip_synth = resolved_action == "stem_rebalance_only"
    remix_from_scratch = resolved_action in ("keep_vocal_new_beat", "keep_vocal_complete_xl")
    complete_from_vocal = resolved_action == "keep_vocal_complete_xl"
    engine_override: str | None = None
    mrt3_role: str | None = None
    retake_sec: float | None = explicit_retake_sec
    retake_variance: float | None = None

    if resolved_action == "stem_rebalance_only":
        remix_strength = 0.0
    elif resolved_action == "evolve_identity":
        # Sweet spot for sculpting the SAME song without throwing away its soul
        remix_strength = 0.44
        if any(k in low for k in ("subtle", "slightly", "tiny tweak", "mostly same")):
            remix_strength = 0.34
        elif any(k in low for k in ("radical", "way different", "completely flip", "heavily")):
            remix_strength = 0.62
    elif resolved_action == "micro_variation_seed":
        remix_strength = 0.40
        retake_variance = 0.28
        if any(k in low for k in ("subtle", "tiny", "gentle")):
            retake_variance = 0.18
        elif any(k in low for k in ("bold", "fresh drop", "wild", "heavier")):
            retake_variance = 0.38
        prompt_fragments.append(
            "seed-locked micro-variation preserving the winning hook and 4x4 pocket while "
            "refreshing drum fills, bass bounce, and Drop 2 energy"
        )
    elif resolved_action == "redo_drop2_surgical":
        remix_strength = 0.64
        if retake_sec is None:
            if parent_drop2_sec is not None and parent_drop2_sec > 8.0:
                retake_sec = round(max(8.0, float(parent_drop2_sec) - 3.5), 2)
            elif parent_duration_sec is not None and parent_duration_sec > 30.0:
                retake_sec = round(float(parent_duration_sec) * 0.52, 2)
            else:
                retake_sec = 60.0
        prompt_fragments.append(
            "keep intro and drop 1 identity, rebuild drop 2 with a heavier octave-jumping "
            "4x4 bassline switch-up and crisp 1-beat pre-drop silence cutout"
        )
    elif resolved_action == "keep_vocal_complete_xl":
        remix_strength = 0.72
        engine_override = "ace_step_15_xl_base"
        prompt_fragments.append(
            "vocal-reactive 2026 4x4 speed garage accompaniment generated directly around the "
            "isolated real acapella with open 700-3500 Hz midrange vocal pocket"
        )
    elif resolved_action == "keep_vocal_new_beat":
        remix_strength = 0.65
        prompt_fragments.append(
            "brand-new key-matched club instrumental built from scratch around the isolated vocal "
            "with open 700-3500 Hz midrange pocket"
        )
    else:  # overdub_layer_mrt3
        remix_strength = 0.50
        engine_override = "magenta_rt3_layer"
        if any(k in low for k in ("perc", "hat", "shaker", "drum", "conga", "rimshot")):
            mrt3_role = "percussion"
        elif any(k in low for k in ("synth", "chord", "organ", "stab", "rhodes")):
            mrt3_role = "synth"
        elif any(k in low for k in ("pad", "atmosphere", "texture")):
            mrt3_role = "pads"
        else:
            mrt3_role = "bass"

    if note_clean:
        prompt_fragments.insert(0, f"Producer tuning note: {note_clean}")
    compiled_delta = ". ".join(dict.fromkeys(p.strip(". ") for p in prompt_fragments if p.strip()))

    return SongSculptPlan(
        sculpt_action=resolved_action,
        parent_job_id=str(parent_job_id or "").strip(),
        parent_filename=str(parent_filename or "").strip(),
        source_drive_file_id=str(source_drive_file_id or "").strip(),
        sculpt_note=note_clean,
        stem_gains_db=gains,
        extra_bass_punch=bass_punch,
        extra_dub_space=dub_space,
        skip_neural_synth=skip_synth,
        resolved_remix_strength=remix_strength,
        resolved_retake_at_sec=retake_sec,
        resolved_remix_from_scratch=remix_from_scratch,
        resolved_engine_override=engine_override,
        resolved_mrt3_role=mrt3_role,
        resolved_melodic_density=density_override,
        resolved_retake_variance=retake_variance,
        resolved_complete_from_vocal=complete_from_vocal,
        compiled_prompt_delta=compiled_delta,
    )


def record_song_version_lineage(
    lineage_path: Path = DEFAULT_SONG_VERSIONS_PATH,
    *,
    job_id: str,
    parent_job_id: str = "",
    filename: str,
    genre: str,
    engine: str,
    sculpt_action: str = "origin",
    sculpt_note: str = "",
    stem_gains_db: Mapping[str, float] | None = None,
    drive_file_id: str = "",
    drive_mp3_file_id: str = "",
    drive_mp3_link: str = "",
    bpm: float = 0.0,
    key_camelot: str = "",
    drop2_sec: float | None = None,
    duration_sec: float = 0.0,
) -> dict[str, Any]:
    """Append a secret-free version node (`v1 -> v2 -> v3`) to `docs/song_versions.json`."""
    existing_versions: list[dict[str, Any]] = []
    if lineage_path.is_file():
        try:
            loaded = json.loads(lineage_path.read_text(encoding="utf-8"))
            raw_list = loaded.get("versions", []) if isinstance(loaded, dict) else []
            if isinstance(raw_list, list):
                existing_versions = [v for v in raw_list if isinstance(v, dict)]
        except Exception:
            existing_versions = []

    parent_clean = str(parent_job_id or "").strip()
    root_id = str(job_id)
    version_num = 1
    if parent_clean:
        parent_node = next(
            (v for v in existing_versions if str(v.get("job_id", "")) == parent_clean),
            None,
        )
        if parent_node is not None:
            root_id = str(parent_node.get("song_root_id") or parent_clean)
            same_root = [
                int(v.get("version_number", 1))
                for v in existing_versions
                if str(v.get("song_root_id", "")) == root_id
            ]
            version_num = (max(same_root) if same_root else 1) + 1
        else:
            root_id = parent_clean
            version_num = 2

    node: dict[str, Any] = {
        "job_id": str(job_id),
        "song_root_id": root_id,
        "parent_job_id": parent_clean or None,
        "version_number": version_num,
        "version_label": f"v{version_num}",
        "filename": str(filename),
        "target_genre": str(genre),
        "engine": str(engine),
        "sculpt_action": str(sculpt_action or "origin"),
        "sculpt_note": str(sculpt_note or "")[:300],
        "stem_gains_db": parse_stem_gains_db(stem_gains_db),
        "drive_file_id": str(drive_file_id or ""),
        "drive_mp3_file_id": str(drive_mp3_file_id or ""),
        "drive_mp3_link": str(drive_mp3_link or ""),
        "bpm": round(float(bpm), 2) if bpm else 0.0,
        "key_camelot": str(key_camelot or ""),
        "drop2_sec": round(float(drop2_sec), 2) if drop2_sec is not None else None,
        "duration_sec": round(float(duration_sec), 2) if duration_sec else 0.0,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # Replace same job_id if re-recorded, keep newest first, cap at MAX_STORED_SONG_VERSIONS
    deduped = [v for v in existing_versions if str(v.get("job_id", "")) != str(job_id)]
    deduped.insert(0, node)
    deduped = deduped[:MAX_STORED_SONG_VERSIONS]

    payload = {
        "schema_version": "1.0",
        "updated_utc": node["created_utc"],
        "versions": deduped,
    }
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    lineage_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return node


SCULPT_QUICK_PRESETS: dict[str, dict[str, Any]] = {
    "club_sub_punch": {
        "label": "Club Sub & Punch (~3m)",
        "sculpt_action": "stem_rebalance_only",
        "sculpt_note": (
            "Keep drums and vocal hook intact, boost bassline +3.4 dB with warm analog bass punch, "
            "tuck synths/pads -2.5 dB into wide dub space, lift drums +0.8 dB"
        ),
        "stem_gains_db": {"drums": 0.8, "bass": 3.4, "vocals": 0.6, "other": -2.5},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
    "vip_dubplate_no_vocals": {
        "label": "VIP Dubplate · No Vocals (~3m)",
        "sculpt_action": "stem_rebalance_only",
        "sculpt_note": (
            "Strip vocals -9 dB for a pure peak-time club dubplate, push drums +1.2 dB and warm "
            "analog bass +2.8 dB, tuck pads -1.6 dB with stereo dub space"
        ),
        "stem_gains_db": {"drums": 1.2, "bass": 2.8, "vocals": -9.0, "other": -1.6},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
    "vocal_front_clear": {
        "label": "Vocal Front & Clear (~3m)",
        "sculpt_action": "stem_rebalance_only",
        "sculpt_note": (
            "Bring lead vocal +2.8 dB front-and-center, carve synths/pads -2.8 dB out of vocal "
            "pocket, keep drums +0.4 dB and bass +1.0 dB tight with subtle dub tail"
        ),
        "stem_gains_db": {"drums": 0.4, "bass": 1.0, "vocals": 2.8, "other": -2.8},
        "extra_bass_punch": False,
        "extra_dub_space": True,
    },
    "redo_drop2_harder": {
        "label": "Rebuild Drop 2 Harder",
        "sculpt_action": "redo_drop2_surgical",
        "sculpt_note": (
            "Keep Drop 1 and intro untouched; rebuild Drop 2 with a heavier, grittier bassline "
            "switch-up, crisp 1-beat dead-stop fakeout, and extra percussive micro-fills"
        ),
        "stem_gains_db": {"drums": 0.5, "bass": 1.5, "vocals": 0.0, "other": -1.0},
        "extra_bass_punch": True,
        "extra_dub_space": False,
    },
    "keep_vocal_speed_garage": {
        "label": "Keep Vocal · Speed Garage (136)",
        "sculpt_action": "keep_vocal_new_beat",
        "sculpt_note": (
            "Keep the isolated real vocal locked in key and rebuild a bouncy 136 BPM London "
            "Speed Garage 4x4 club beat from scratch with warm warped sub-bass and M1 organ stabs"
        ),
        "stem_gains_db": {"drums": 0.5, "bass": 1.5, "vocals": 0.5, "other": -1.0},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
    "darker_underground": {
        "label": "Darker & Less Melodic",
        "sculpt_action": "evolve_identity",
        "sculpt_note": (
            "Strip bright melodic chords and pop synths; keep the groove pocket and hook but "
            "shift darker, drier, and more underground with tight swung 909 hats and deep sub"
        ),
        "stem_gains_db": {"drums": 1.0, "bass": 2.0, "vocals": 0.0, "other": -2.0},
        "extra_bass_punch": True,
        "extra_dub_space": False,
    },
    "nu_ukg_4x4_bounce": {
        "label": "2026 4x4 Nu-UKG Bounce (134)",
        "sculpt_action": "evolve_identity",
        "sculpt_note": (
            "Lock punchy four-on-the-floor 909 kick and bright 2&4 clap with 58% swung hats, "
            "bubbly FM organ bassline, and crisp zero-dubstep club clarity"
        ),
        "stem_gains_db": {"drums": 1.2, "bass": 2.4, "vocals": 0.4, "other": -1.5},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
    "boiler_room_rap_flip": {
        "label": "Boiler Room Rap -> Speed Garage",
        "sculpt_action": "keep_vocal_complete_xl",
        "sculpt_note": (
            "Keep the real isolated rap acapella bar-locked on 136 BPM and generate a "
            "vocal-reactive 2026 4x4 London Speed Garage beat with open 700-3500 Hz Mid pocket"
        ),
        "stem_gains_db": {"drums": 0.8, "bass": 2.0, "vocals": 1.0, "other": -1.8},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
    "micro_variation_fresh_drop": {
        "label": "Same Hook · Fresh Drop (Seed Lock)",
        "sculpt_action": "micro_variation_seed",
        "sculpt_note": (
            "Preserve the winning hook and 4x4 pocket via seed-locked micro-variation while "
            "refreshing drum fills, elastic sub bounce, and Drop 2 payoff"
        ),
        "stem_gains_db": {"drums": 0.6, "bass": 1.6, "vocals": 0.0, "other": -1.0},
        "extra_bass_punch": True,
        "extra_dub_space": False,
    },
    "silky_minimal_tech_pocket": {
        "label": "Silky Minimal Deep Tech (129)",
        "sculpt_action": "evolve_identity",
        "sculpt_note": (
            "Tighten into a silky 56% swung 909 minimal deep tech groove with dry rimshots, "
            "walking warm SH-101 mono sub, dusty minor-9th dub stabs, and wide negative space"
        ),
        "stem_gains_db": {"drums": 1.0, "bass": 2.2, "vocals": -0.5, "other": -2.2},
        "extra_bass_punch": True,
        "extra_dub_space": True,
    },
}


def compile_sculpt_preset(
    preset_id: str,
    *,
    parent_job_id: str = "",
    source_drive_file_id: str = "",
    parent_drop2_sec: float | None = None,
    duration_sec: float = 135.0,
) -> SongSculptPlan:
    """Compile one of the 6 battle-tested veteran producer quick-sculpt recipes."""
    key = str(preset_id or "").strip().lower()
    preset = SCULPT_QUICK_PRESETS.get(key)
    if preset is None:
        raise ValueError(
            f"Unknown sculpt preset '{preset_id}'; valid presets: "
            f"{', '.join(sorted(SCULPT_QUICK_PRESETS))}"
        )
    return compile_sculpt_plan(
        sculpt_action=str(preset["sculpt_action"]),
        sculpt_note=str(preset["sculpt_note"]),
        parent_job_id=parent_job_id,
        source_drive_file_id=source_drive_file_id,
        stem_gains_db=preset["stem_gains_db"],
        extra_bass_punch=bool(preset["extra_bass_punch"]),
        extra_dub_space=bool(preset["extra_dub_space"]),
        parent_drop2_sec=parent_drop2_sec,
        parent_duration_sec=duration_sec,
    )


def should_fast_sculpt_instead_of_resynth(
    *,
    overall_score: float,
    groove_match_score: float,
    small_speaker_bass_translation: float,
    hard_red_flags: tuple[str, ...] | list[str] = (),
) -> SongSculptPlan | None:
    """Recommend fast `club_sub_punch` stem sculpt (`v1->v2`) instead of discarding a killer hook.

    Triggers when a track already nails groove & musicality (`overall >= 8.0`, `groove >= 8.0`,
    zero genre-whiplash/static/off-key flags) and ONLY needs analog bass-punch & pad-tuck balance.
    """
    blocking_flags = {
        "mid_track_genre_whiplash",
        "static_or_clipped_artifact",
        "off_key_vocal_clash",
        "robotic_textbook_intro_or_outro",
    }
    if any(str(f).strip().lower() in blocking_flags for f in hard_red_flags):
        return None
    if (
        float(overall_score) >= 8.0
        and float(groove_match_score) >= 8.0
        and 0.0 < float(small_speaker_bass_translation) < 0.45
    ):
        return compile_sculpt_preset("club_sub_punch")
    return None
