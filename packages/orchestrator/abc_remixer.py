"""Clean-room pure-Python symbolic ABC melody & harmony remixer (zero VRAM, <30 ms CPU).

Compatible with ACE Music V1 Flash (`--abc` / `--score`), SheetSage2, and YuE2 dual-track
(`V: Vocal` / `V: Ins`) as well as single-track ABC scores. Strictly preserves 1:1 vocal
note-attack count (lyric syllable lock) across all melodic recomposition strategies and
intra-bar rhythm jitter transforms.

CLI:
    python -m packages.orchestrator.abc_remixer --in song.abc --strategy core_preserving \
        --core-similarity 0.30 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

ContourStrategy = Literal[
    "core_preserving",
    "auto_contrast",
    "arch_climax",
    "invert_contour",
    "shift_peak",
]
ReharmonizeMode = Literal[
    "keep_chords",
    "color_substitute",
    "functional_reharm",
    "strip_chords_melody_only",
]
InsTrackMode = Literal[
    "clear_to_rests",
    "keep_original",
    "recompose_riff",
]

CONTOUR_STRATEGIES: tuple[ContourStrategy, ...] = (
    "core_preserving",
    "auto_contrast",
    "arch_climax",
    "invert_contour",
    "shift_peak",
)
REHARMONIZE_MODES: tuple[ReharmonizeMode, ...] = (
    "keep_chords",
    "color_substitute",
    "functional_reharm",
    "strip_chords_melody_only",
)
INS_TRACK_MODES: tuple[InsTrackMode, ...] = (
    "clear_to_rests",
    "keep_original",
    "recompose_riff",
)

_LETTER_TO_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)
_FLAT_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)
_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_MAJOR_FIFTHS: dict[str, int] = {
    "C": 0,
    "G": 1,
    "D": 2,
    "A": 3,
    "E": 4,
    "B": 5,
    "F#": 6,
    "C#": 7,
    "F": -1,
    "Bb": -2,
    "Eb": -3,
    "Ab": -4,
    "Db": -5,
    "Gb": -6,
    "Cb": -7,
}
_MINOR_FIFTHS: dict[str, int] = {
    "A": 0,
    "E": 1,
    "B": 2,
    "F#": 3,
    "C#": 4,
    "G#": 5,
    "D#": 6,
    "A#": 7,
    "D": -1,
    "G": -2,
    "C": -3,
    "F": -4,
    "Bb": -5,
    "Eb": -6,
    "Ab": -7,
}
_MAJOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE_INTERVALS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)
_MODE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": _MAJOR_SCALE_INTERVALS,
    "minor": _MINOR_SCALE_INTERVALS,
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
}
_PC_TO_SHARP_NAME: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_PC_TO_FLAT_NAME: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

_ABC_TAG_RE = re.compile(r"<abc>\s*(.*?)\s*</abc>", re.DOTALL | re.IGNORECASE)
_BARLINE_RE = re.compile(r"(\|\||\|\]|\|:|:\||::|\[\||\|[12]|\[[12]|\|)")
_NOTE_RE = re.compile(r"^(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)(\d*/\d*|\d+)?(-)?$")
_REST_RE = re.compile(r"^([zZxX])(\d*/\d*|\d+)?$")
_CHORD_NOTE_RE = re.compile(r"^\[([^\]]+)\](\d*/\d*|\d+)?(-)?$")
_CHORD_SYM_RE = re.compile(r'^"([^"]*)"$')
_CHORD_PARSE_RE = re.compile(r"^([A-G])([#b])?([^/]*)(?:/([A-G][#b]?))?$")
_TOKEN_SCAN_RE = re.compile(
    r'"[^"]*"'  # chord symbols
    r"|![^!]+!"  # !decoration!
    r"|\+[^+]+\+"  # +decoration+
    r"|\[(?:[A-Za-z]:[^\]]+)\]"  # inline header [M:3/4] [K:Gm]
    r"|\[(?:(?:\^\^|\^|__|_|=)?[A-Ga-g][',]*(?:\d*/\d*|\d+)?\s*)+\](?:\d*/\d*|\d+)?-?"  # [CEG]2
    r"|\|\||\|\]|\|:|:\||::|\[\||\|[12]|\[[12]|\|"  # barlines
    r"|\(\d+(?::\d+){0,2}"  # tuplets (3
    r"|[()]"  # slurs
    r"|(?:(?:\^\^|\^|__|_|=)?[A-Ga-g][',]*(?:\d*/\d*|\d+)?-?)"  # single pitched note
    r"|(?:[zZxX](?:\d*/\d*|\d+)?)"  # rest
    r"|[~HLMOPSTuv.]"  # single-char decorations
    r"|\S+"  # fallback passthrough
)


@dataclass(frozen=True)
class KeySignature:
    """Parsed ABC key signature with scale degrees and accidental defaults."""

    raw: str
    tonic_name: str
    tonic_pc: int
    mode: str
    accidentals: dict[str, int]
    scale_pcs: tuple[int, ...]
    prefer_flats: bool


@dataclass
class ABCToken:
    """Single tokenized item inside an ABC bar."""

    kind: Literal["note", "chord_notes", "rest", "chord_sym", "deco", "inline_hdr", "other"]
    raw: str
    midi: int | None = None
    chord_midis: list[int] = field(default_factory=list)
    duration: Fraction = field(default_factory=lambda: Fraction(1, 1))
    tied: bool = False
    is_tied_continuation: bool = False
    chord_text: str = ""
    rest_char: str = "z"


@dataclass
class ABCBar:
    """Single measure inside an ABC voice track."""

    bar_index: int
    leading_barline: str = ""
    tokens: list[ABCToken] = field(default_factory=list)
    trailing_barline: str = "|"
    lyric_lines: list[str] = field(default_factory=list)


@dataclass
class ABCTrack:
    """Single voice track (e.g., `V: Vocal` or `V: Ins`)."""

    voice_id: str
    voice_header_line: str
    is_vocal: bool
    bars: list[ABCBar] = field(default_factory=list)


@dataclass
class ParsedABCScore:
    """Structured representation of an ABC notation score."""

    headers: dict[str, str]
    header_order: list[str]
    extra_header_lines: list[str]
    meter: tuple[int, int]
    unit_length: Fraction
    tempo_beat: Fraction
    tempo_bpm: float
    key: KeySignature
    tracks: list[ABCTrack]
    has_explicit_voices: bool


@dataclass(frozen=True)
class ABCSimilarityReport:
    """Telemetry comparing original and remixed ABC vocal melody & harmony."""

    pitch_4gram_overlap_ratio: float
    contour_correlation: float
    chord_change_ratio: float
    dialect_valid: bool
    dialect_issues: tuple[str, ...]
    vocal_note_attacks_original: int
    vocal_note_attacks_remixed: int
    total_bars: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_4gram_overlap_ratio": self.pitch_4gram_overlap_ratio,
            "contour_correlation": self.contour_correlation,
            "chord_change_ratio": self.chord_change_ratio,
            "dialect_valid": self.dialect_valid,
            "dialect_issues": list(self.dialect_issues),
            "vocal_note_attacks_original": self.vocal_note_attacks_original,
            "vocal_note_attacks_remixed": self.vocal_note_attacks_remixed,
            "total_bars": self.total_bars,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True)
class ABCRemixResult:
    """Complete output of pure-Python symbolic ABC melody & harmony recomposition."""

    remixed_abc: str
    recommended_max_duration: float
    syllable_count_preserved: bool
    similarity_report: ABCSimilarityReport
    strategy: ContourStrategy
    reharmonize_mode: ReharmonizeMode
    ins_track_mode: InsTrackMode
    core_similarity: float
    variation_strength: float
    rhythm_jitter: float
    seed: int

    def to_wrapped_abc(self) -> str:
        """Wrap clean ABC score in `<abc>...</abc>` delimiters for Flash conditioning."""
        return wrap_abc_block(self.remixed_abc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "remixed_abc": self.remixed_abc,
            "recommended_max_duration": self.recommended_max_duration,
            "syllable_count_preserved": self.syllable_count_preserved,
            "similarity_report": self.similarity_report.to_dict(),
            "strategy": self.strategy,
            "reharmonize_mode": self.reharmonize_mode,
            "ins_track_mode": self.ins_track_mode,
            "core_similarity": self.core_similarity,
            "variation_strength": self.variation_strength,
            "rhythm_jitter": self.rhythm_jitter,
            "seed": self.seed,
        }


def strip_abc_wrapper(text: str) -> str:
    """Extract raw ABC notation from optional `<abc>...</abc>` XML tags."""
    raw = (text or "").strip()
    match = _ABC_TAG_RE.search(raw)
    if match:
        return match.group(1).strip()
    return raw


def wrap_abc_block(abc_text: str) -> str:
    """Wrap raw ABC score cleanly in `<abc>...</abc>` delimiters."""
    body = strip_abc_wrapper(abc_text)
    return f"<abc>\n{body}\n</abc>"


def extract_abc_from_text(text: str) -> str | None:
    """Extract an ABC score embedded in `<abc>...</abc>` tags or raw ABC headers."""
    raw = (text or "").strip()
    if not raw:
        return None
    match = _ABC_TAG_RE.search(raw)
    if match and match.group(1).strip():
        return match.group(1).strip()
    if re.search(r"(?m)^X:\s*\d+", raw) and re.search(r"(?m)^K:\s*[A-Ga-g]", raw):
        return raw
    return None


def parse_key_signature(raw_key: str) -> KeySignature:
    """Parse an ABC `K:` field (e.g., `K:Am`, `K:F#m`, `K:Bb`, `K:D dorian`)."""
    cleaned = (raw_key or "C").strip()
    # Strip trailing clef/transpose directives like `K:Am clef=treble`
    cleaned = re.split(r"\s+(?:clef|middle|transpose|octave)=", cleaned, maxsplit=1)[0].strip()
    match = re.match(r"^([A-Ga-g])([#b])?\s*(.*)$", cleaned)
    if not match:
        return parse_key_signature("C")
    letter = match.group(1).upper()
    acc = match.group(2) or ""
    mode_raw = (match.group(3) or "").strip().lower()
    tonic_name = f"{letter}{acc}"

    mode = "major"
    if mode_raw in ("m", "min", "minor", "aeolian", "aeo"):
        mode = "minor"
    elif mode_raw.startswith("dor"):
        mode = "dorian"
    elif mode_raw.startswith("phr"):
        mode = "phrygian"
    elif mode_raw.startswith("lyd"):
        mode = "lydian"
    elif mode_raw.startswith("mix"):
        mode = "mixolydian"
    elif mode_raw.startswith("loc"):
        mode = "locrian"

    acc_offset = 1 if acc == "#" else (-1 if acc == "b" else 0)
    tonic_pc = (_LETTER_TO_PC[letter] + acc_offset) % 12
    intervals = _MODE_INTERVALS.get(mode, _MAJOR_SCALE_INTERVALS)
    scale_pcs = tuple((tonic_pc + iv) % 12 for iv in intervals)

    if mode == "minor":
        fifths = _MINOR_FIFTHS.get(tonic_name, 0)
    else:
        fifths = _MAJOR_FIFTHS.get(tonic_name, 0)
        if mode == "dorian":
            fifths -= 2
        elif mode == "phrygian":
            fifths -= 4
        elif mode == "lydian":
            fifths += 1
        elif mode == "mixolydian":
            fifths -= 1
        elif mode == "locrian":
            fifths -= 5

    fifths = max(-7, min(7, fifths))
    accidentals: dict[str, int] = {ltr: 0 for ltr in _LETTER_TO_PC}
    if fifths > 0:
        for ltr in _SHARP_ORDER[:fifths]:
            accidentals[ltr] = 1
    elif fifths < 0:
        for ltr in _FLAT_ORDER[: abs(fifths)]:
            accidentals[ltr] = -1

    prefer_flats = fifths < 0 or acc == "b"
    return KeySignature(
        raw=cleaned or "C",
        tonic_name=tonic_name,
        tonic_pc=tonic_pc,
        mode=mode,
        accidentals=accidentals,
        scale_pcs=scale_pcs,
        prefer_flats=prefer_flats,
    )


def parse_meter(raw_meter: str) -> tuple[int, int]:
    """Parse ABC `M:` meter into `(numerator, denominator)`."""
    cleaned = (raw_meter or "4/4").strip()
    if cleaned == "C":
        return (4, 4)
    if cleaned == "C|":
        return (2, 2)
    match = re.match(r"^(\d+)\s*/\s*(\d+)$", cleaned)
    if match:
        num = max(1, int(match.group(1)))
        den = max(1, int(match.group(2)))
        return (num, den)
    return (4, 4)


def parse_fraction_str(raw_frac: str, *, default: Fraction = Fraction(1, 8)) -> Fraction:
    """Parse an ABC ratio string like `1/8`, `3/2`, `/2`, `2`, `/`."""
    cleaned = (raw_frac or "").strip()
    if not cleaned:
        return default
    if "/" not in cleaned:
        try:
            val = int(cleaned)
            return Fraction(max(1, val), 1)
        except ValueError:
            return default
    # Handle multiple slashes like `//` -> 1/4
    if set(cleaned) == {"/"}:
        return Fraction(1, 2 ** len(cleaned))
    left, right = cleaned.split("/", 1)
    num = int(left) if left.strip() else 1
    den = int(right) if right.strip() else 2
    if den <= 0:
        return default
    return Fraction(max(1, num), den)


def format_duration_suffix(dur: Fraction) -> str:
    """Format a positive duration multiplier (in L: units) to canonical ABC syntax."""
    if dur == Fraction(1, 1):
        return ""
    if dur.denominator == 1:
        return str(dur.numerator)
    if dur.numerator == 1:
        return f"/{dur.denominator}"
    return f"{dur.numerator}/{dur.denominator}"


def parse_tempo(raw_tempo: str) -> tuple[Fraction, float]:
    """Parse ABC `Q:` header into `(beat_unit_whole_fraction, bpm)`."""
    cleaned = (raw_tempo or "1/4=120").strip()
    # Remove quoted tempo labels e.g. Q:"Allegro" 1/4=132
    cleaned = re.sub(r'"[^"]*"', "", cleaned).strip()
    match = re.match(r"^(\d+/\d+)\s*=\s*(\d+(?:\.\d+)?)$", cleaned)
    if match:
        beat = parse_fraction_str(match.group(1), default=Fraction(1, 4))
        bpm = max(30.0, min(300.0, float(match.group(2))))
        return beat, bpm
    num_match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if num_match:
        bpm = max(30.0, min(300.0, float(num_match.group(1))))
        return Fraction(1, 4), bpm
    return Fraction(1, 4), 120.0


def _abc_note_to_midi(
    acc_str: str | None,
    letter: str,
    oct_marks: str,
    key_sig: KeySignature,
    bar_accidentals: dict[tuple[str, int], int],
) -> int:
    is_lower = letter.islower()
    upper = letter.upper()
    octave = 5 if is_lower else 4
    for ch in oct_marks:
        if ch == "'":
            octave += 1
        elif ch == ",":
            octave -= 1

    if acc_str:
        acc_val = {"^^": 2, "^": 1, "=": 0, "_": -1, "__": -2}[acc_str]
        bar_accidentals[(upper, octave)] = acc_val
    else:
        acc_val = bar_accidentals.get((upper, octave), key_sig.accidentals.get(upper, 0))

    midi = (octave + 1) * 12 + _LETTER_TO_PC[upper] + acc_val
    return max(24, min(108, midi))


def midi_to_abc_pitch(
    midi: int,
    key_sig: KeySignature,
    bar_accidentals: dict[tuple[str, int], int],
) -> str:
    """Spell an integer MIDI pitch into key-aware ABC notation updating bar accidentals."""
    clamped = max(24, min(108, midi))
    pc = clamped % 12

    # First try to match a diatonic spelling matching the active key signature
    chosen_letter: str | None = None
    chosen_acc: int = 0
    for ltr, base_pc in _LETTER_TO_PC.items():
        key_acc = key_sig.accidentals.get(ltr, 0)
        if (base_pc + key_acc) % 12 == pc:
            chosen_letter = ltr
            chosen_acc = key_acc
            break

    if chosen_letter is None:
        table = _FLAT_SPELLING if key_sig.prefer_flats else _SHARP_SPELLING
        chosen_letter, chosen_acc = table[pc]

    # Compute octave consistent with chosen letter + accidental
    octave = round((clamped - _LETTER_TO_PC[chosen_letter] - chosen_acc) / 12.0) - 1
    effective = bar_accidentals.get(
        (chosen_letter, octave), key_sig.accidentals.get(chosen_letter, 0)
    )
    acc_prefix = ""
    if chosen_acc != effective:
        acc_prefix = {2: "^^", 1: "^", 0: "=", -1: "_", -2: "__"}.get(chosen_acc, "")
        bar_accidentals[(chosen_letter, octave)] = chosen_acc

    if octave >= 5:
        body = chosen_letter.lower() + ("'" * (octave - 5))
    else:
        body = chosen_letter.upper() + ("," * (4 - octave))
    return f"{acc_prefix}{body}"


def _classify_voice_is_vocal(voice_id: str, voice_header: str) -> bool:
    combined = f"{voice_id} {voice_header}".lower()
    if any(tok in combined for tok in ("ins", "inst", "accomp", "piano", "bass", "drum", "guitar")):
        return False
    if any(tok in combined for tok in ("voc", "mel", "lead", "sing", "voice", "1")):
        return True
    return True


def _parse_single_token(
    raw_tok: str,
    key_sig: KeySignature,
    bar_accidentals: dict[tuple[str, int], int],
    prev_tied: bool,
) -> tuple[ABCToken, bool]:
    chord_sym_m = _CHORD_SYM_RE.match(raw_tok)
    if chord_sym_m:
        return (
            ABCToken(
                kind="chord_sym",
                raw=raw_tok,
                duration=Fraction(0, 1),
                chord_text=chord_sym_m.group(1),
            ),
            prev_tied,
        )

    if raw_tok.startswith("[") and raw_tok.endswith("]") and len(raw_tok) > 3 and raw_tok[2] == ":":
        return ABCToken(kind="inline_hdr", raw=raw_tok, duration=Fraction(0, 1)), prev_tied

    chord_note_m = _CHORD_NOTE_RE.match(raw_tok)
    if chord_note_m:
        inner = chord_note_m.group(1)
        dur = parse_fraction_str(chord_note_m.group(2) or "", default=Fraction(1, 1))
        tied = bool(chord_note_m.group(3))
        sub_midis: list[int] = []
        for sub in re.findall(r"(?:\^\^|\^|__|_|=)?[A-Ga-g][',]*", inner):
            nm = _NOTE_RE.match(sub)
            if nm:
                sub_midis.append(
                    _abc_note_to_midi(
                        nm.group(1), nm.group(2), nm.group(3), key_sig, bar_accidentals
                    )
                )
        top_midi = max(sub_midis) if sub_midis else 60
        return (
            ABCToken(
                kind="chord_notes",
                raw=raw_tok,
                midi=top_midi,
                chord_midis=sub_midis,
                duration=dur,
                tied=tied,
                is_tied_continuation=prev_tied,
            ),
            tied,
        )

    rest_m = _REST_RE.match(raw_tok)
    if rest_m:
        r_char = rest_m.group(1)
        dur = parse_fraction_str(rest_m.group(2) or "", default=Fraction(1, 1))
        return (
            ABCToken(kind="rest", raw=raw_tok, duration=dur, rest_char=r_char),
            False,
        )

    note_m = _NOTE_RE.match(raw_tok)
    if note_m:
        midi = _abc_note_to_midi(
            note_m.group(1), note_m.group(2), note_m.group(3), key_sig, bar_accidentals
        )
        dur = parse_fraction_str(note_m.group(4) or "", default=Fraction(1, 1))
        tied = bool(note_m.group(5))
        return (
            ABCToken(
                kind="note",
                raw=raw_tok,
                midi=midi,
                duration=dur,
                tied=tied,
                is_tied_continuation=prev_tied,
            ),
            tied,
        )

    if (
        (raw_tok.startswith("!") and raw_tok.endswith("!"))
        or (raw_tok.startswith("+") and raw_tok.endswith("+"))
        or raw_tok in ("~", ".", "H", "L", "M", "O", "P", "S", "T", "u", "v")
    ):
        return ABCToken(kind="deco", raw=raw_tok, duration=Fraction(0, 1)), prev_tied

    return ABCToken(kind="other", raw=raw_tok, duration=Fraction(0, 1)), prev_tied


def parse_abc_score(abc_text: str) -> ParsedABCScore:
    """Parse single-track or dual-track (`V: Vocal` / `V: Ins`) ABC notation."""
    clean = strip_abc_wrapper(abc_text)
    if not clean:
        raise ValueError("Empty ABC score provided.")

    headers: dict[str, str] = {}
    header_order: list[str] = []
    extra_header_lines: list[str] = []
    body_lines: list[str] = []
    in_body = False

    for raw_line in clean.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%%"):
            if not in_body:
                extra_header_lines.append(stripped)
            continue
        if stripped.startswith("%"):
            continue

        if not in_body:
            hdr_m = re.match(r"^([A-Za-z]):\s*(.*)$", stripped)
            if hdr_m:
                field_key = hdr_m.group(1)
                field_val = hdr_m.group(2).strip()
                if field_key == "V":
                    # Header-level V: declaration before K: is preserved; voice body follows K:
                    extra_header_lines.append(stripped)
                    continue
                if field_key not in headers:
                    header_order.append(field_key)
                headers[field_key] = field_val
                if field_key == "K":
                    in_body = True
                continue
            # Body started without explicit K:
            in_body = True
            body_lines.append(stripped)
        else:
            body_lines.append(stripped)

    headers.setdefault("X", "1")
    if "X" not in header_order:
        header_order.insert(0, "X")
    headers.setdefault("M", "4/4")
    meter = parse_meter(headers["M"])
    default_l = (
        Fraction(1, 8) if Fraction(meter[0], meter[1]) >= Fraction(3, 4) else Fraction(1, 16)
    )
    unit_length = parse_fraction_str(headers.get("L", ""), default=default_l)
    if "L" not in headers:
        headers["L"] = f"{unit_length.numerator}/{unit_length.denominator}"
        header_order.append("L")
    tempo_beat, tempo_bpm = parse_tempo(headers.get("Q", "1/4=120"))
    if "Q" not in headers:
        headers["Q"] = f"{tempo_beat.numerator}/{tempo_beat.denominator}={round(tempo_bpm)}"
        header_order.append("Q")
    key_sig = parse_key_signature(headers.get("K", "C"))
    if "K" not in headers:
        headers["K"] = key_sig.raw
        header_order.append("K")

    tracks_by_id: dict[str, ABCTrack] = {}
    track_order: list[str] = []
    has_explicit_voices = False
    active_voice_id = "Vocal"
    tied_state_by_voice: dict[str, bool] = {}

    def _get_or_create_track(v_id: str, v_hdr: str) -> ABCTrack:
        if v_id not in tracks_by_id:
            # First declared voice is vocal unless explicitly marked instrumental
            if not track_order:
                is_voc = _classify_voice_is_vocal(v_id, v_hdr)
            else:
                is_voc = _classify_voice_is_vocal(v_id, v_hdr) and not any(
                    tracks_by_id[existing].is_vocal for existing in track_order
                )
            tracks_by_id[v_id] = ABCTrack(
                voice_id=v_id,
                voice_header_line=v_hdr,
                is_vocal=is_voc,
                bars=[],
            )
            track_order.append(v_id)
            tied_state_by_voice[v_id] = False
        return tracks_by_id[v_id]

    for line in body_lines:
        # Strip inline trailing comments (%)
        code_part = line.split("%", 1)[0].strip()
        if not code_part:
            continue
        if code_part.startswith(("w:", "W:")):
            track = _get_or_create_track(active_voice_id, f"V: {active_voice_id}")
            if track.bars:
                track.bars[-1].lyric_lines.append(code_part)
            continue
        v_match = re.match(r"^V:\s*(.+)$", code_part)
        if v_match:
            has_explicit_voices = True
            v_rest = v_match.group(1).strip()
            v_id = v_rest.split()[0] if v_rest else "Vocal"
            active_voice_id = v_id
            _get_or_create_track(v_id, code_part)
            continue

        # Handle inline [V:Vocal] prefix on a body line
        inline_v = re.match(r"^\[V:\s*([^\]]+)\]\s*(.*)$", code_part)
        if inline_v:
            has_explicit_voices = True
            v_rest = inline_v.group(1).strip()
            v_id = v_rest.split()[0] if v_rest else "Vocal"
            active_voice_id = v_id
            _get_or_create_track(v_id, f"V: {v_rest}")
            code_part = inline_v.group(2).strip()
            if not code_part:
                continue

        track = _get_or_create_track(active_voice_id, f"V: {active_voice_id}")
        raw_tokens = _TOKEN_SCAN_RE.findall(code_part)
        current_tokens: list[ABCToken] = []
        leading_barline = ""
        bar_accidentals: dict[tuple[str, int], int] = {}
        prev_tied = tied_state_by_voice.get(active_voice_id, False)

        for raw_tok in raw_tokens:
            if _BARLINE_RE.fullmatch(raw_tok):
                if not current_tokens and not leading_barline and raw_tok in ("|:", "[|", "||"):
                    leading_barline = raw_tok
                    continue
                if current_tokens or leading_barline:
                    track.bars.append(
                        ABCBar(
                            bar_index=len(track.bars),
                            leading_barline=leading_barline,
                            tokens=current_tokens,
                            trailing_barline=raw_tok,
                        )
                    )
                    current_tokens = []
                    leading_barline = ""
                    bar_accidentals = {}
                elif track.bars:
                    # Double/closing barline immediately following previous bar
                    track.bars[-1].trailing_barline = raw_tok
                continue

            tok, prev_tied = _parse_single_token(raw_tok, key_sig, bar_accidentals, prev_tied)
            current_tokens.append(tok)

        if current_tokens:
            track.bars.append(
                ABCBar(
                    bar_index=len(track.bars),
                    leading_barline=leading_barline,
                    tokens=current_tokens,
                    trailing_barline="|",
                )
            )
        tied_state_by_voice[active_voice_id] = prev_tied

    tracks = [tracks_by_id[vid] for vid in track_order]
    if not tracks:
        raise ValueError("No musical bars found in ABC score.")
    if not any(t.is_vocal for t in tracks):
        tracks[0].is_vocal = True

    return ParsedABCScore(
        headers=headers,
        header_order=header_order,
        extra_header_lines=extra_header_lines,
        meter=meter,
        unit_length=unit_length,
        tempo_beat=tempo_beat,
        tempo_bpm=tempo_bpm,
        key=key_sig,
        tracks=tracks,
        has_explicit_voices=has_explicit_voices,
    )


def compute_recommended_max_duration(parsed: ParsedABCScore) -> float:
    """Compute exact musical duration in seconds from meter, tempo (`Q:`), and bar count."""
    measure_whole = Fraction(parsed.meter[0], parsed.meter[1])
    sec_per_whole = (60.0 / float(parsed.tempo_bpm)) / float(parsed.tempo_beat)
    bar_units = measure_whole / parsed.unit_length

    # Compute exact bar duration sum across tracks; fall back to bar count * measure length
    max_whole_units = Fraction(0, 1)
    for track in parsed.tracks:
        track_whole = Fraction(0, 1)
        for bar in track.bars:
            bar_sum = Fraction(0, 1)
            has_multi_rest = False
            for tok in bar.tokens:
                if tok.kind == "rest" and tok.rest_char in ("Z", "X"):
                    track_whole += measure_whole * tok.duration
                    has_multi_rest = True
                elif tok.kind in ("note", "chord_notes", "rest"):
                    bar_sum += tok.duration
            if not has_multi_rest:
                if bar_sum > 0:
                    # Snap bars within 10% of nominal measure length to exact meter length
                    if abs(float(bar_sum - bar_units)) <= 1e-6:
                        track_whole += measure_whole
                    else:
                        track_whole += bar_sum * parsed.unit_length
                else:
                    track_whole += measure_whole
        if track_whole > max_whole_units:
            max_whole_units = track_whole

    if max_whole_units <= 0:
        total_bars = max((len(t.bars) for t in parsed.tracks), default=1)
        exact_sec = float(total_bars) * float(measure_whole) * sec_per_whole
    else:
        exact_sec = float(max_whole_units) * sec_per_whole

    return round(max(1.0, min(600.0, exact_sec)), 2)


def _parse_chord_symbol(chord_text: str) -> tuple[int, str, str] | None:
    """Parse chord string into `(root_pc, quality_str, slash_bass)` or None if N.C."""
    cleaned = chord_text.strip()
    if not cleaned or cleaned.upper() in ("NC", "N.C.", "N.C"):
        return None
    m = _CHORD_PARSE_RE.match(cleaned)
    if not m:
        return None
    letter = m.group(1)
    acc = m.group(2) or ""
    quality = (m.group(3) or "").strip()
    slash = (m.group(4) or "").strip()
    acc_off = 1 if acc == "#" else (-1 if acc == "b" else 0)
    root_pc = (_LETTER_TO_PC[letter] + acc_off) % 12
    return root_pc, quality, slash


def _chord_pitch_classes(chord_text: str, key_sig: KeySignature) -> tuple[int, ...]:
    parsed = _parse_chord_symbol(chord_text)
    if parsed is None:
        return (
            key_sig.tonic_pc,
            key_sig.scale_pcs[2],
            key_sig.scale_pcs[4],
        )
    root_pc, quality, _ = parsed
    q = quality.lower()
    if "dim" in q or "°" in q:
        ivs: tuple[int, ...] = (0, 3, 6, 9) if "7" in q else (0, 3, 6)
    elif "aug" in q or "+" in q:
        ivs = (0, 4, 8)
    elif "sus4" in q:
        ivs = (0, 5, 7, 10) if "7" in q else (0, 5, 7)
    elif "sus2" in q:
        ivs = (0, 2, 7)
    elif q.startswith("m") and not q.startswith("maj"):
        if "9" in q:
            ivs = (0, 3, 7, 10, 2)
        elif "7" in q:
            ivs = (0, 3, 7, 10)
        elif "6" in q:
            ivs = (0, 3, 7, 9)
        else:
            ivs = (0, 3, 7)
    elif "maj7" in q or "maj9" in q:
        ivs = (0, 4, 7, 11)
    elif "7" in q or "9" in q or "13" in q:
        ivs = (0, 4, 7, 10)
    elif "6" in q:
        ivs = (0, 4, 7, 9)
    else:
        ivs = (0, 4, 7)
    return tuple((root_pc + iv) % 12 for iv in ivs)


def _format_pc_name(pc: int, key_sig: KeySignature) -> str:
    table = _PC_TO_FLAT_NAME if key_sig.prefer_flats else _PC_TO_SHARP_NAME
    return table[pc % 12]


def _reharmonize_chord(
    chord_text: str,
    *,
    mode: ReharmonizeMode,
    key_sig: KeySignature,
    is_cadence_bar: bool,
    bar_idx: int,
) -> str | None:
    """Transform a chord symbol under `reharmonize_mode` (returns None when stripped)."""
    if mode == "strip_chords_melody_only":
        return None
    if mode == "keep_chords":
        return chord_text

    parsed = _parse_chord_symbol(chord_text)
    if parsed is None:
        return chord_text
    root_pc, quality, slash = parsed
    q = quality.lower()
    rel_pc = (root_pc - key_sig.tonic_pc) % 12
    root_name = _format_pc_name(root_pc, key_sig)
    slash_suffix = f"/{slash}" if slash else ""

    if mode == "color_substitute":
        # Upgrade plain triads & dom7 to rich color voicings preserving root motion
        if q in ("", "maj"):
            if rel_pc == 7:
                new_q = "7sus4"
            elif bar_idx % 2 == 1:
                new_q = "6"
            else:
                new_q = "maj7"
            return f"{root_name}{new_q}{slash_suffix}"
        if q in ("m", "min"):
            return f"{root_name}m7{slash_suffix}"
        if q == "7":
            return f"{root_name}7sus4{slash_suffix}"
        if q == "sus":
            return f"{root_name}sus4{slash_suffix}"
        return chord_text

    # functional_reharm: lock phrase-start & cadence chords; swap I<->vi and IV<->ii
    if is_cadence_bar:
        return chord_text

    is_minor_key = key_sig.mode == "minor"
    if not is_minor_key:
        # Major key functional substitutions: I <-> vi, IV <-> ii
        if rel_pc == 0 and not q.startswith("m"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 9, key_sig)
            return f"{sub_root}m7"
        if rel_pc == 9 and q.startswith("m") and not q.startswith("maj"):
            sub_root = _format_pc_name(key_sig.tonic_pc, key_sig)
            return f"{sub_root}maj7"
        if rel_pc == 5 and not q.startswith("m"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 2, key_sig)
            return f"{sub_root}m7"
        if rel_pc == 2 and q.startswith("m") and not q.startswith("maj"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 5, key_sig)
            return f"{sub_root}maj7"
        if rel_pc == 7:
            return f"{root_name}7sus4{slash_suffix}"
    else:
        # Minor key functional substitutions: i <-> bIII, iv <-> bVI / ii
        if rel_pc == 0 and q.startswith("m") and not q.startswith("maj"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 3, key_sig)
            return f"{sub_root}maj7"
        if rel_pc == 3 and not q.startswith("m"):
            sub_root = _format_pc_name(key_sig.tonic_pc, key_sig)
            return f"{sub_root}m7"
        if rel_pc == 5 and q.startswith("m") and not q.startswith("maj"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 8, key_sig)
            return f"{sub_root}maj7"
        if rel_pc == 8 and not q.startswith("m"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 5, key_sig)
            return f"{sub_root}m7"
        if rel_pc == 10 and not q.startswith("m"):
            sub_root = _format_pc_name(key_sig.tonic_pc + 7, key_sig)
            return f"{sub_root}m7"

    return chord_text


def _apply_reharmonization(
    parsed: ParsedABCScore,
    mode: ReharmonizeMode,
) -> tuple[float, dict[int, str]]:
    """Apply chord reharmonization across all tracks; return `(chord_change_ratio, bar_chords)`."""
    total_chords = 0
    changed_chords = 0
    bar_chords: dict[int, str] = {}
    last_active_chord = ""

    for track in parsed.tracks:
        total_bars = len(track.bars)
        for bar_idx, bar in enumerate(track.bars):
            is_cadence = bar_idx == 0 or bar_idx == total_bars - 1 or ((bar_idx + 1) % 4 == 0)
            new_tokens: list[ABCToken] = []
            for tok in bar.tokens:
                if tok.kind == "chord_sym":
                    total_chords += 1
                    updated = _reharmonize_chord(
                        tok.chord_text,
                        mode=mode,
                        key_sig=parsed.key,
                        is_cadence_bar=is_cadence,
                        bar_idx=bar_idx,
                    )
                    if updated is None:
                        changed_chords += 1
                        continue
                    if updated != tok.chord_text:
                        changed_chords += 1
                    tok.chord_text = updated
                    tok.raw = f'"{updated}"'
                    last_active_chord = updated
                    if track.is_vocal and bar_idx not in bar_chords:
                        bar_chords[bar_idx] = updated
                    new_tokens.append(tok)
                else:
                    new_tokens.append(tok)
            bar.tokens = new_tokens
            if track.is_vocal and bar_idx not in bar_chords and last_active_chord:
                bar_chords[bar_idx] = last_active_chord

    ratio = round(changed_chords / float(total_chords), 4) if total_chords > 0 else 0.0
    return ratio, bar_chords


@dataclass
class _VocalNoteRef:
    bar_idx: int
    tok_idx: int
    token: ABCToken
    orig_midi: int
    beat_pos: float
    chord_pcs: tuple[int, ...]
    is_tied_continuation: bool
    is_cadence_anchor: bool
    is_hook_repeat: bool


def _collect_vocal_notes(
    vocal_track: ABCTrack,
    key_sig: KeySignature,
    bar_chords: dict[int, str],
    unit_length: Fraction,
) -> list[_VocalNoteRef]:
    refs: list[_VocalNoteRef] = []
    total_bars = len(vocal_track.bars)
    active_chord = ""

    for bar_idx, bar in enumerate(vocal_track.bars):
        if bar_idx in bar_chords:
            active_chord = bar_chords[bar_idx]
        pos_units = Fraction(0, 1)
        bar_note_indices: list[int] = []

        for tok_idx, tok in enumerate(bar.tokens):
            if tok.kind == "chord_sym":
                active_chord = tok.chord_text
                continue
            if tok.kind in ("note", "chord_notes") and tok.midi is not None:
                chord_pcs = _chord_pitch_classes(active_chord, key_sig)
                beat_pos = float(pos_units * unit_length * 4)
                bar_note_indices.append(len(refs))
                refs.append(
                    _VocalNoteRef(
                        bar_idx=bar_idx,
                        tok_idx=tok_idx,
                        token=tok,
                        orig_midi=tok.midi,
                        beat_pos=beat_pos,
                        chord_pcs=chord_pcs,
                        is_tied_continuation=tok.is_tied_continuation,
                        is_cadence_anchor=False,
                        is_hook_repeat=False,
                    )
                )
                pos_units += tok.duration
            elif tok.kind == "rest":
                pos_units += tok.duration

        # Mark phrase-ending cadence anchor (last sounding note of every 4th bar & final bar)
        if bar_note_indices and (((bar_idx + 1) % 4 == 0) or (bar_idx == total_bars - 1)):
            refs[bar_note_indices[-1]].is_cadence_anchor = True

    # Mark repeated-note hook cells (adjacent identical pitches)
    for i in range(1, len(refs)):
        if refs[i].orig_midi == refs[i - 1].orig_midi and not refs[i].is_tied_continuation:
            refs[i].is_hook_repeat = True
            refs[i - 1].is_hook_repeat = True

    return refs


def _snap_pitch(
    target: float,
    allowed_pcs: Sequence[int],
    *,
    prev_midi: int | None,
    lo: int,
    hi: int,
    avoid_midi: int | None = None,
    max_leap: int = 7,
) -> int:
    allowed_set = {pc % 12 for pc in allowed_pcs}
    candidates = [p for p in range(lo, hi + 1) if (p % 12) in allowed_set]
    if not candidates:
        candidates = list(range(lo, hi + 1))

    if avoid_midi is not None and len(candidates) > 1:
        filtered = [p for p in candidates if p != avoid_midi]
        if filtered:
            candidates = filtered

    best_pitch = candidates[0]
    best_cost = float("inf")
    for p in candidates:
        cost = abs(float(p) - target)
        if prev_midi is not None:
            leap = abs(p - prev_midi)
            if leap > max_leap:
                cost += (leap - max_leap) * 2.5
            elif leap > 4:
                cost += (leap - 4) * 0.45
        if cost < best_cost:
            best_cost = cost
            best_pitch = p
    return best_pitch


def _compute_pearson(xs: Sequence[int], ys: Sequence[int]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 1.0 if (n == 1 and xs[0] == ys[0]) else 0.0
    mean_x = sum(xs[:n]) / float(n)
    mean_y = sum(ys[:n]) / float(n)
    num = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n))
    den_x = math.sqrt(sum((xs[i] - mean_x) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ys[i] - mean_y) ** 2 for i in range(n)))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return round(max(-1.0, min(1.0, num / (den_x * den_y))), 4)


def _compute_pitch_4gram_overlap(orig_pitches: Sequence[int], new_pitches: Sequence[int]) -> float:
    """Compute 4-gram pitch-interval overlap ratio in `[0.0, 1.0]`."""
    if len(orig_pitches) < 4 or len(new_pitches) < 4:
        if not orig_pitches or not new_pitches:
            return 0.0
        n = min(len(orig_pitches), len(new_pitches))
        matches = sum(1 for i in range(n) if orig_pitches[i] == new_pitches[i])
        return round(matches / float(n), 4)

    orig_grams = Counter(
        (
            orig_pitches[i + 1] - orig_pitches[i],
            orig_pitches[i + 2] - orig_pitches[i + 1],
            orig_pitches[i + 3] - orig_pitches[i + 2],
        )
        for i in range(len(orig_pitches) - 3)
    )
    new_grams = Counter(
        (
            new_pitches[i + 1] - new_pitches[i],
            new_pitches[i + 2] - new_pitches[i + 1],
            new_pitches[i + 3] - new_pitches[i + 2],
        )
        for i in range(len(new_pitches) - 3)
    )
    total_orig = sum(orig_grams.values())
    if total_orig <= 0:
        return 0.0
    overlap = sum(min(count, new_grams.get(gram, 0)) for gram, count in orig_grams.items())
    return round(overlap / float(total_orig), 4)


def _recompose_core_preserving(
    refs: list[_VocalNoteRef],
    key_sig: KeySignature,
    *,
    core_similarity: float,
    variation_strength: float,
    seed: int,
    lo: int,
    hi: int,
) -> list[int]:
    """Keep hooks, phrase-ending cadences, & section register arc; monotonically controlled."""
    if not refs:
        return []
    sim = max(0.0, min(1.0, float(core_similarity)))
    var = max(0.30, min(1.0, float(variation_strength)))
    rng = random.Random(seed)

    total_bars = max((r.bar_idx for r in refs), default=0) + 1
    mid_bar = max(1, total_bars // 2)

    # Preserve low-verse / high-chorus register arc
    verse_pitches = [r.orig_midi for r in refs if r.bar_idx < mid_bar]
    chorus_pitches = [r.orig_midi for r in refs if r.bar_idx >= mid_bar]
    verse_mean = sum(verse_pitches) / float(len(verse_pitches)) if verse_pitches else 64.0
    chorus_mean = sum(chorus_pitches) / float(len(chorus_pitches)) if chorus_pitches else verse_mean

    # Deterministic per-note retention threshold: strictly monotonic in `core_similarity`
    # Hook notes receive lower threshold so they are retained earliest as `core_similarity` rises.
    bar_scores: dict[int, float] = {}
    for b in range(total_bars):
        bar_scores[b] = rng.random()

    # Pre-generate deterministic target offsets per note so candidate pitch choices stay stable
    note_offsets: list[float] = [rng.choice([-4.0, -3.0, -2.0, 2.0, 3.0, 4.0]) for _ in refs]

    out: list[int] = []
    prev_midi: int | None = None
    for idx, ref in enumerate(refs):
        if ref.is_tied_continuation and prev_midi is not None:
            out.append(prev_midi)
            continue
        if ref.is_cadence_anchor:
            out.append(ref.orig_midi)
            prev_midi = ref.orig_midi
            continue

        # Effective retention rank in [0, 1); hooks biased to be kept first
        rank = bar_scores[ref.bar_idx] * (0.72 if ref.is_hook_repeat else 1.0)
        if sim >= 1.0 or (sim > 0.0 and rank < sim):
            out.append(ref.orig_midi)
            prev_midi = ref.orig_midi
            continue

        sec_center = verse_mean if ref.bar_idx < mid_bar else chorus_mean
        is_strong_beat = (ref.beat_pos % 2.0) < 0.25
        allowed = ref.chord_pcs if is_strong_beat else key_sig.scale_pcs
        offset = note_offsets[idx] * (0.65 + 0.6 * var)
        # Blend toward section register arc so verse stays lower and chorus stays higher
        target = 0.55 * (ref.orig_midi + offset) + 0.45 * (sec_center + 0.5 * offset)
        chosen = _snap_pitch(
            target,
            allowed,
            prev_midi=prev_midi,
            lo=lo,
            hi=hi,
            avoid_midi=ref.orig_midi,
            max_leap=7,
        )
        out.append(chosen)
        prev_midi = chosen
    return out


def _recompose_arch_climax(
    refs: list[_VocalNoteRef],
    key_sig: KeySignature,
    *,
    variation_strength: float,
    seed: int,
    lo: int,
    hi: int,
) -> list[int]:
    if not refs:
        return []
    var = max(0.30, min(1.0, float(variation_strength)))
    rng = random.Random(seed)
    span = max(6.0, float(hi - lo))
    peak_frac = 0.65 + rng.uniform(-0.08, 0.10)

    out: list[int] = []
    prev_midi: int | None = None
    for ref in refs:
        if ref.is_tied_continuation and prev_midi is not None:
            out.append(prev_midi)
            continue
        phrase_pos = ((ref.bar_idx % 4) + min(3.99, ref.beat_pos) / 4.0) / 4.0
        if phrase_pos <= peak_frac:
            arch = phrase_pos / max(0.05, peak_frac)
        else:
            arch = max(0.0, 1.0 - (phrase_pos - peak_frac) / max(0.05, 1.0 - peak_frac))
        arch_pitch = lo + 1.5 + arch * (span - 2.5) + rng.uniform(-1.2, 1.2)
        target = (1.0 - var) * ref.orig_midi + var * arch_pitch
        is_strong = (ref.beat_pos % 2.0) < 0.25
        allowed = ref.chord_pcs if (is_strong or ref.is_cadence_anchor) else key_sig.scale_pcs
        chosen = _snap_pitch(target, allowed, prev_midi=prev_midi, lo=lo, hi=hi, max_leap=7)
        out.append(chosen)
        prev_midi = chosen
    return out


def _recompose_invert_contour(
    refs: list[_VocalNoteRef],
    key_sig: KeySignature,
    *,
    variation_strength: float,
    seed: int,
    lo: int,
    hi: int,
) -> list[int]:
    if not refs:
        return []
    var = max(0.30, min(1.0, float(variation_strength)))
    rng = random.Random(seed)
    sorted_p = sorted(r.orig_midi for r in refs)
    pivot = float(sorted_p[len(sorted_p) // 2]) + rng.uniform(-1.0, 1.0)

    out: list[int] = []
    prev_midi: int | None = None
    for ref in refs:
        if ref.is_tied_continuation and prev_midi is not None:
            out.append(prev_midi)
            continue
        inverted = 2.0 * pivot - float(ref.orig_midi)
        target = (1.0 - var) * float(ref.orig_midi) + var * inverted
        is_strong = (ref.beat_pos % 2.0) < 0.25
        allowed = ref.chord_pcs if is_strong else key_sig.scale_pcs
        chosen = _snap_pitch(target, allowed, prev_midi=prev_midi, lo=lo, hi=hi, max_leap=7)
        out.append(chosen)
        prev_midi = chosen
    return out


def _recompose_shift_peak(
    refs: list[_VocalNoteRef],
    key_sig: KeySignature,
    *,
    variation_strength: float,
    seed: int,
    lo: int,
    hi: int,
) -> list[int]:
    if not refs:
        return []
    var = max(0.30, min(1.0, float(variation_strength)))
    rng = random.Random(seed)

    # Group into 4-bar phrases and rotate each phrase's peak contour index
    by_phrase: dict[int, list[int]] = {}
    for idx, ref in enumerate(refs):
        by_phrase.setdefault(ref.bar_idx // 4, []).append(idx)

    shifted_targets: list[float] = [float(r.orig_midi) for r in refs]
    for indices in by_phrase.values():
        n = len(indices)
        if n < 2:
            continue
        pitches = [refs[i].orig_midi for i in indices]
        shift = max(1, (n // 3) + rng.randint(0, max(1, n // 4))) % n
        if shift == 0:
            shift = 1
        rotated = pitches[shift:] + pitches[:shift]
        for pos, ref_idx in enumerate(indices):
            shifted_targets[ref_idx] = (1.0 - var) * float(refs[ref_idx].orig_midi) + var * float(
                rotated[pos]
            )

    out: list[int] = []
    prev_midi: int | None = None
    for idx, ref in enumerate(refs):
        if ref.is_tied_continuation and prev_midi is not None:
            out.append(prev_midi)
            continue
        is_strong = (ref.beat_pos % 2.0) < 0.25
        allowed = ref.chord_pcs if is_strong else key_sig.scale_pcs
        chosen = _snap_pitch(
            shifted_targets[idx], allowed, prev_midi=prev_midi, lo=lo, hi=hi, max_leap=7
        )
        out.append(chosen)
        prev_midi = chosen
    return out


def _recompose_auto_contrast(
    refs: list[_VocalNoteRef],
    key_sig: KeySignature,
    *,
    variation_strength: float,
    seed: int,
    lo: int,
    hi: int,
) -> list[int]:
    """Generate contrasting contour with automated 4-gram overlap & Pearson r<=0.45 retry gate."""
    if not refs:
        return []
    orig_attacks = [r.orig_midi for r in refs if not r.is_tied_continuation]
    var = max(0.55, min(1.0, float(variation_strength)))
    sorted_p = sorted(r.orig_midi for r in refs)
    pivot = float(sorted_p[len(sorted_p) // 2])
    span = max(6.0, float(hi - lo))

    best_pitches: list[int] = [r.orig_midi for r in refs]
    best_rank: tuple[int, float, float] = (1, 1.0, 1.0)

    for attempt in range(12):
        rng = random.Random(seed + attempt * 997)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        freq = rng.uniform(1.1, 2.6)
        candidate: list[int] = []
        prev_midi: int | None = None

        for idx, ref in enumerate(refs):
            if ref.is_tied_continuation and prev_midi is not None:
                candidate.append(prev_midi)
                continue
            # Invert around pivot + counter-phase wave + interval reversal
            inv_pitch = 2.0 * pivot - float(ref.orig_midi)
            wave = math.sin(phase + freq * (idx / max(4.0, len(refs) / 3.0)) * math.pi)
            wave_pitch = pivot + wave * (span * 0.42)
            # Deliberately oppose original step direction
            step_bias = 0.0
            if idx > 0:
                orig_step = ref.orig_midi - refs[idx - 1].orig_midi
                if orig_step > 0:
                    step_bias = -2.5
                elif orig_step < 0:
                    step_bias = 2.5
                else:
                    step_bias = rng.choice([-3.0, 3.0])

            target = 0.52 * inv_pitch + 0.48 * wave_pitch + step_bias * var + rng.uniform(-1.5, 1.5)
            is_strong = (ref.beat_pos % 2.0) < 0.25
            allowed = ref.chord_pcs if is_strong else key_sig.scale_pcs
            chosen = _snap_pitch(
                target,
                allowed,
                prev_midi=prev_midi,
                lo=lo,
                hi=hi,
                avoid_midi=ref.orig_midi if attempt > 0 else None,
                max_leap=7,
            )
            candidate.append(chosen)
            prev_midi = chosen

        cand_attacks = [
            p for p, r in zip(candidate, refs, strict=True) if not r.is_tied_continuation
        ]
        pearson_r = _compute_pearson(orig_attacks, cand_attacks)
        overlap = _compute_pitch_4gram_overlap(orig_attacks, cand_attacks)
        fails_corr = 0 if pearson_r <= 0.45 else 1
        rank = (fails_corr, overlap, max(0.0, pearson_r))
        if rank < best_rank:
            best_rank = rank
            best_pitches = candidate
        if fails_corr == 0 and overlap <= 0.15:
            break

    return best_pitches


def _apply_rhythm_jitter(
    vocal_track: ABCTrack,
    *,
    rhythm_jitter: float,
    seed: int,
) -> None:
    """Redistribute ticks between adjacent sounding notes inside each bar.

    Strictly preserves total bar duration and exact 1:1 vocal note-attack count.
    """
    jitter = max(0.0, min(0.50, float(rhythm_jitter)))
    if jitter <= 0.0:
        return
    rng = random.Random(seed ^ 0x5A17)
    min_dur = Fraction(1, 2)

    for bar in vocal_track.bars:
        note_positions = [
            i
            for i, tok in enumerate(bar.tokens)
            if tok.kind in ("note", "chord_notes") and not tok.tied and not tok.is_tied_continuation
        ]
        # Pairwise non-overlapping adjacent note tokens inside the same bar
        pair_idx = 0
        while pair_idx + 1 < len(note_positions):
            i_a = note_positions[pair_idx]
            i_b = note_positions[pair_idx + 1]
            # Only jitter directly adjacent note tokens (skip if separated by rest)
            has_rest_between = any(bar.tokens[k].kind == "rest" for k in range(i_a + 1, i_b))
            if has_rest_between:
                pair_idx += 1
                continue

            if rng.random() > min(0.95, jitter * 1.9):
                pair_idx += 2
                continue

            tok_a = bar.tokens[i_a]
            tok_b = bar.tokens[i_b]
            step_delta = (
                Fraction(1, 2) if min(tok_a.duration, tok_b.duration) >= 1 else Fraction(1, 4)
            )
            direction = 1 if rng.random() < 0.5 else -1
            delta = step_delta * direction

            new_a = tok_a.duration + delta
            new_b = tok_b.duration - delta
            if new_a >= min_dur and new_b >= min_dur:
                tok_a.duration = new_a
                tok_b.duration = new_b
            else:
                # Try opposite direction
                new_a = tok_a.duration - delta
                new_b = tok_b.duration + delta
                if new_a >= min_dur and new_b >= min_dur:
                    tok_a.duration = new_a
                    tok_b.duration = new_b
            pair_idx += 2


def _transform_ins_track(
    ins_track: ABCTrack,
    *,
    mode: InsTrackMode,
    meter: tuple[int, int],
    unit_length: Fraction,
    key_sig: KeySignature,
    bar_chords: dict[int, str],
    seed: int,
) -> None:
    """Apply `ins_track_mode` (`clear_to_rests`, `keep_original`, or `recompose_riff`)."""
    if mode == "keep_original":
        return

    bar_units = Fraction(meter[0], meter[1]) / unit_length
    rng = random.Random(seed ^ 0x1A57)

    for bar_idx, bar in enumerate(ins_track.bars):
        kept_chords = [tok for tok in bar.tokens if tok.kind == "chord_sym"]
        kept_inline = [tok for tok in bar.tokens if tok.kind == "inline_hdr"]

        if mode == "clear_to_rests":
            rest_tok = ABCToken(
                kind="rest",
                raw=f"z{format_duration_suffix(bar_units)}",
                duration=bar_units,
                rest_char="z",
            )
            bar.tokens = [*kept_inline, *kept_chords, rest_tok]
            continue

        # recompose_riff: chord-tone rhythmic pulse filling exact bar_units
        chord_txt = kept_chords[0].chord_text if kept_chords else bar_chords.get(bar_idx, "")
        chord_pcs = _chord_pitch_classes(chord_txt, key_sig)
        # Build 4-note or 2-note riff pattern summing strictly to bar_units
        riff_tokens: list[ABCToken] = [*kept_inline, *kept_chords]
        rem = bar_units
        step_dur = Fraction(2, 1) if bar_units >= 4 else Fraction(1, 1)
        beat_i = 0
        while rem > 0:
            dur = min(step_dur, rem)
            pc = chord_pcs[(beat_i + rng.randint(0, 1)) % len(chord_pcs)]
            midi = 48 + pc
            if beat_i % 2 == 1 and midi + 12 <= 67:
                midi += 12
            riff_tokens.append(
                ABCToken(
                    kind="note",
                    raw="",
                    midi=midi,
                    duration=dur,
                    tied=False,
                    is_tied_continuation=False,
                )
            )
            rem -= dur
            beat_i += 1
        bar.tokens = riff_tokens


def _render_bar(bar: ABCBar, key_sig: KeySignature) -> str:
    bar_accidentals: dict[tuple[str, int], int] = {}
    parts: list[str] = []
    if bar.leading_barline:
        parts.append(bar.leading_barline)

    for tok in bar.tokens:
        if tok.kind == "note" and tok.midi is not None:
            pitch_str = midi_to_abc_pitch(tok.midi, key_sig, bar_accidentals)
            dur_str = format_duration_suffix(tok.duration)
            tie_str = "-" if tok.tied else ""
            parts.append(f"{pitch_str}{dur_str}{tie_str}")
        elif tok.kind == "chord_notes" and tok.chord_midis:
            spelled = "".join(
                midi_to_abc_pitch(m, key_sig, bar_accidentals) for m in tok.chord_midis
            )
            dur_str = format_duration_suffix(tok.duration)
            tie_str = "-" if tok.tied else ""
            parts.append(f"[{spelled}]{dur_str}{tie_str}")
        elif tok.kind == "rest":
            dur_str = format_duration_suffix(tok.duration)
            parts.append(f"{tok.rest_char}{dur_str}")
        elif tok.kind == "chord_sym":
            parts.append(f'"{tok.chord_text}"')
        else:
            parts.append(tok.raw)

    body = " ".join(p for p in parts if p)
    return f"{body} {bar.trailing_barline}".strip()


def _render_abc_score(parsed: ParsedABCScore) -> str:
    lines: list[str] = []
    canonical_order = ["X", "T", "C", "M", "L", "Q", "K"]
    emitted: set[str] = set()
    for key in canonical_order:
        if key in parsed.headers and key != "K":
            lines.append(f"{key}:{parsed.headers[key]}")
            emitted.add(key)
    for key in parsed.header_order:
        if key not in emitted and key != "K" and key in parsed.headers:
            lines.append(f"{key}:{parsed.headers[key]}")
            emitted.add(key)
    for extra in parsed.extra_header_lines:
        lines.append(extra)
    lines.append(f"K:{parsed.headers['K']}")

    for track in parsed.tracks:
        if parsed.has_explicit_voices or len(parsed.tracks) > 1:
            lines.append(track.voice_header_line)
        bars_per_line = 4
        for start in range(0, len(track.bars), bars_per_line):
            chunk = track.bars[start : start + bars_per_line]
            bar_strs = [_render_bar(b, parsed.key) for b in chunk]
            lines.append(" ".join(bar_strs))
            for b in chunk:
                for lyric_line in b.lyric_lines:
                    lines.append(lyric_line)

    return "\n".join(lines).strip() + "\n"


def _validate_abc_dialect(
    abc_text: str,
    *,
    orig_attacks: int,
    remixed_attacks: int,
) -> tuple[bool, tuple[str, ...]]:
    issues: list[str] = []
    for req_hdr in ("X:", "M:", "L:", "K:"):
        if not re.search(rf"(?m)^{re.escape(req_hdr)}", abc_text):
            issues.append(f"missing_header:{req_hdr}")
    if abc_text.count('"') % 2 != 0:
        issues.append("unbalanced_chord_quotes")
    if orig_attacks != remixed_attacks:
        issues.append(f"syllable_count_mismatch:{orig_attacks}!={remixed_attacks}")
    if remixed_attacks <= 0:
        issues.append("empty_vocal_track")
    return (len(issues) == 0, tuple(issues))


def remix_abc_score(
    abc_text: str,
    *,
    contour_strategy: ContourStrategy = "core_preserving",
    core_similarity: float = 0.30,
    variation_strength: float = 0.65,
    rhythm_jitter: float = 0.00,
    reharmonize_mode: ReharmonizeMode = "keep_chords",
    ins_track_mode: InsTrackMode = "clear_to_rests",
    seed: int = 42,
) -> ABCRemixResult:
    """Recompose a dual-track or single-track ABC melody/harmony score in pure Python."""
    t0 = time.perf_counter()
    if contour_strategy not in CONTOUR_STRATEGIES:
        raise ValueError(
            f"Unsupported contour_strategy '{contour_strategy}'; expected {CONTOUR_STRATEGIES}"
        )
    if reharmonize_mode not in REHARMONIZE_MODES:
        raise ValueError(
            f"Unsupported reharmonize_mode '{reharmonize_mode}'; expected {REHARMONIZE_MODES}"
        )
    if ins_track_mode not in INS_TRACK_MODES:
        raise ValueError(
            f"Unsupported ins_track_mode '{ins_track_mode}'; expected {INS_TRACK_MODES}"
        )

    clamped_sim = round(max(0.0, min(1.0, float(core_similarity))), 4)
    clamped_var = round(max(0.30, min(1.0, float(variation_strength))), 4)
    clamped_jitter = round(max(0.0, min(0.50, float(rhythm_jitter))), 4)
    seed_int = int(seed)

    parsed = parse_abc_score(abc_text)
    chord_change_ratio, bar_chords = _apply_reharmonization(parsed, reharmonize_mode)

    vocal_track = next((t for t in parsed.tracks if t.is_vocal), parsed.tracks[0])
    refs = _collect_vocal_notes(vocal_track, parsed.key, bar_chords, parsed.unit_length)
    orig_attacks = [r.orig_midi for r in refs if not r.is_tied_continuation]

    if refs:
        lo = max(48, min(r.orig_midi for r in refs) - 3)
        hi = min(84, max(r.orig_midi for r in refs) + 4)
        if hi - lo < 8:
            hi = min(84, lo + 10)

        if contour_strategy == "core_preserving":
            new_pitches = _recompose_core_preserving(
                refs,
                parsed.key,
                core_similarity=clamped_sim,
                variation_strength=clamped_var,
                seed=seed_int,
                lo=lo,
                hi=hi,
            )
        elif contour_strategy == "auto_contrast":
            new_pitches = _recompose_auto_contrast(
                refs,
                parsed.key,
                variation_strength=clamped_var,
                seed=seed_int,
                lo=lo,
                hi=hi,
            )
        elif contour_strategy == "arch_climax":
            new_pitches = _recompose_arch_climax(
                refs,
                parsed.key,
                variation_strength=clamped_var,
                seed=seed_int,
                lo=lo,
                hi=hi,
            )
        elif contour_strategy == "invert_contour":
            new_pitches = _recompose_invert_contour(
                refs,
                parsed.key,
                variation_strength=clamped_var,
                seed=seed_int,
                lo=lo,
                hi=hi,
            )
        else:
            new_pitches = _recompose_shift_peak(
                refs,
                parsed.key,
                variation_strength=clamped_var,
                seed=seed_int,
                lo=lo,
                hi=hi,
            )

        for ref, new_midi in zip(refs, new_pitches, strict=True):
            delta = new_midi - ref.orig_midi
            ref.token.midi = new_midi
            if ref.token.kind == "chord_notes" and ref.token.chord_midis:
                ref.token.chord_midis = [max(36, min(96, m + delta)) for m in ref.token.chord_midis]

    if clamped_jitter > 0.0:
        _apply_rhythm_jitter(vocal_track, rhythm_jitter=clamped_jitter, seed=seed_int)

    for track in parsed.tracks:
        if not track.is_vocal:
            _transform_ins_track(
                track,
                mode=ins_track_mode,
                meter=parsed.meter,
                unit_length=parsed.unit_length,
                key_sig=parsed.key,
                bar_chords=bar_chords,
                seed=seed_int,
            )

    remixed_abc = _render_abc_score(parsed)

    # Re-parse rendered ABC to guarantee dialect round-trip & exact 1:1 attack preservation
    reparsed = parse_abc_score(remixed_abc)
    reparsed_vocal = next((t for t in reparsed.tracks if t.is_vocal), reparsed.tracks[0])
    reparsed_refs = _collect_vocal_notes(reparsed_vocal, reparsed.key, {}, reparsed.unit_length)
    remixed_attacks = [r.orig_midi for r in reparsed_refs if not r.is_tied_continuation]

    syllable_ok = len(orig_attacks) == len(remixed_attacks)
    dialect_valid, dialect_issues = _validate_abc_dialect(
        remixed_abc,
        orig_attacks=len(orig_attacks),
        remixed_attacks=len(remixed_attacks),
    )
    recommended_max_duration = compute_recommended_max_duration(reparsed)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    report = ABCSimilarityReport(
        pitch_4gram_overlap_ratio=_compute_pitch_4gram_overlap(orig_attacks, remixed_attacks),
        contour_correlation=_compute_pearson(orig_attacks, remixed_attacks),
        chord_change_ratio=chord_change_ratio,
        dialect_valid=dialect_valid,
        dialect_issues=dialect_issues,
        vocal_note_attacks_original=len(orig_attacks),
        vocal_note_attacks_remixed=len(remixed_attacks),
        total_bars=max((len(t.bars) for t in reparsed.tracks), default=0),
        elapsed_ms=elapsed_ms,
    )

    return ABCRemixResult(
        remixed_abc=remixed_abc,
        recommended_max_duration=recommended_max_duration,
        syllable_count_preserved=syllable_ok,
        similarity_report=report,
        strategy=contour_strategy,
        reharmonize_mode=reharmonize_mode,
        ins_track_mode=ins_track_mode,
        core_similarity=clamped_sim,
        variation_strength=clamped_var,
        rhythm_jitter=clamped_jitter,
        seed=seed_int,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-Python symbolic ABC melody & harmony remixer ($0 VRAM, <30 ms CPU)."
    )
    parser.add_argument("--in", dest="input_path", required=True, help="Input .abc score file path")
    parser.add_argument("--out", dest="output_path", default="", help="Optional output .abc path")
    parser.add_argument(
        "--strategy",
        default="core_preserving",
        choices=list(CONTOUR_STRATEGIES),
        help="Melodic contour recomposition strategy",
    )
    parser.add_argument(
        "--core-similarity",
        type=float,
        default=0.30,
        help="Retention factor (0.0-1.0) for core_preserving strategy",
    )
    parser.add_argument(
        "--variation-strength",
        type=float,
        default=0.65,
        help="Contour transform intensity (0.30-1.00)",
    )
    parser.add_argument(
        "--rhythm-jitter",
        type=float,
        default=0.00,
        help="Intra-bar adjacent-note duration jitter (0.00-0.50)",
    )
    parser.add_argument(
        "--reharmonize-mode",
        default="keep_chords",
        choices=list(REHARMONIZE_MODES),
        help="Chord reharmonization mode",
    )
    parser.add_argument(
        "--ins-track-mode",
        default="clear_to_rests",
        choices=list(INS_TRACK_MODES),
        help="Accompaniment V: Ins track transformation mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument(
        "--json",
        dest="emit_json",
        action="store_true",
        help="Print full JSON result including similarity_report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `python -m packages.orchestrator.abc_remixer ...`."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    in_path = Path(str(args.input_path))
    if not in_path.is_file():
        print(f"Input ABC file not found: {in_path}", file=sys.stderr)
        return 1

    raw_abc = in_path.read_text(encoding="utf-8")
    result = remix_abc_score(
        raw_abc,
        contour_strategy=args.strategy,
        core_similarity=float(args.core_similarity),
        variation_strength=float(args.variation_strength),
        rhythm_jitter=float(args.rhythm_jitter),
        reharmonize_mode=args.reharmonize_mode,
        ins_track_mode=args.ins_track_mode,
        seed=int(args.seed),
    )

    if str(args.output_path).strip():
        out_path = Path(str(args.output_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.remixed_abc, encoding="utf-8")

    if args.emit_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.remixed_abc, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
