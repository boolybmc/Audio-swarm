"""CPU $0-GPU Symbolic Music Skill bridge generating groove-locked club MIDI & audio stems.

Supports Sound Cluster DNA targets (`target_bpm`, `target_key_camelot`, `target_swing_ratio`,
`cluster_blueprint`) so symbolic original compositions match the user's Mimic Palette groove.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.contracts import TargetGenre

# Camelot code -> (root MIDI note in bass octave, minor flag)
_CAMELOT_ROOT_MIDI: dict[str, tuple[int, bool]] = {
    "1A": (44, True),  # Ab minor
    "2A": (39, True),  # Eb minor
    "3A": (46, True),  # Bb minor
    "4A": (41, True),  # F minor
    "5A": (36, True),  # C minor
    "6A": (43, True),  # G minor
    "7A": (38, True),  # D minor
    "8A": (45, True),  # A minor
    "9A": (40, True),  # E minor
    "10A": (47, True),  # B minor
    "11A": (42, True),  # F# minor
    "12A": (37, True),  # C# minor
    "1B": (47, False),  # B major
    "2B": (42, False),  # F# major
    "3B": (37, False),  # Db major
    "4B": (44, False),  # Ab major
    "5B": (39, False),  # Eb major
    "6B": (46, False),  # Bb major
    "7B": (41, False),  # F major
    "8B": (36, False),  # C major
    "9B": (43, False),  # G major
    "10B": (38, False),  # D major
    "11B": (45, False),  # A major
    "12B": (40, False),  # E major
}

_GENRE_DEFAULTS: dict[TargetGenre, tuple[float, float, str]] = {
    "uk_garage": (132.0, 60.0, "3A"),
    "speed_garage": (135.0, 58.0, "8A"),
    "bassline": (138.0, 55.0, "6A"),
    "tech_house": (128.0, 51.0, "5A"),
}


@dataclass(frozen=True)
class SymbolicGrooveParams:
    """Resolved tempo, key, and swing targets passed into symbolic MIDI/stem synthesis."""

    genre: TargetGenre
    bpm: float
    key_camelot: str
    swing_ratio_pct: float
    creative_prompt: str
    root_midi: int
    is_minor: bool


@dataclass(frozen=True)
class SymbolicRenderResult:
    """Rendered club mix WAV, optional separated stem WAVs, and SMF Type-1 MIDI path."""

    mix_wav_path: Path
    midi_path: Path | None
    stem_paths: dict[str, Path]
    groove: SymbolicGrooveParams
    duration_sec: float
    sample_rate: int


def compile_symbolic_groove_params(
    genre: TargetGenre,
    *,
    creative_prompt: str = "",
    target_bpm: float | None = None,
    target_key_camelot: str | None = None,
    target_swing_ratio: float | None = None,
    cluster_blueprint: str | None = None,
) -> SymbolicGrooveParams:
    """Resolve effective BPM, Camelot key, swing ratio, and merged prompt for symbolic synth."""
    default_bpm, default_swing, default_key = _GENRE_DEFAULTS.get(genre, (132.0, 58.0, "8A"))
    resolved_bpm = round(
        max(95.0, min(175.0, float(target_bpm) if target_bpm is not None else default_bpm)),
        2,
    )
    resolved_swing = round(
        max(
            45.0,
            min(
                75.0, float(target_swing_ratio) if target_swing_ratio is not None else default_swing
            ),
        ),
        2,
    )
    candidate_key = (target_key_camelot or default_key).strip().upper()
    if candidate_key not in _CAMELOT_ROOT_MIDI:
        candidate_key = default_key
    root_midi, is_minor = _CAMELOT_ROOT_MIDI[candidate_key]

    parts = [p.strip() for p in (creative_prompt, cluster_blueprint or "") if p and p.strip()]
    merged_prompt = " | ".join(parts) if parts else f"{genre.replace('_', ' ')} club groove"
    return SymbolicGrooveParams(
        genre=genre,
        bpm=resolved_bpm,
        key_camelot=candidate_key,
        swing_ratio_pct=resolved_swing,
        creative_prompt=merged_prompt,
        root_midi=root_midi,
        is_minor=is_minor,
    )


def _midi_to_hz(midi_note: int) -> float:
    return float(440.0 * math.pow(2.0, (float(midi_note) - 69.0) / 12.0))


def _encode_vlq(value: int) -> bytes:
    val = max(0, int(value))
    out = bytearray([val & 0x7F])
    val >>= 7
    while val:
        out.insert(0, (val & 0x7F) | 0x80)
        val >>= 7
    return bytes(out)


def _build_midi_track(events: list[tuple[int, bytes]]) -> bytes:
    sorted_events = sorted(events, key=lambda item: item[0])
    body = bytearray()
    last_tick = 0
    for tick, payload in sorted_events:
        delta = max(0, tick - last_tick)
        last_tick = tick
        body.extend(_encode_vlq(delta))
        body.extend(payload)
    body.extend(b"\x00\xff\x2f\x00")  # End of track
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_groove_midi(
    midi_path: Path,
    groove: SymbolicGrooveParams,
    *,
    bars: int = 8,
) -> Path:
    """Write a standard SMF Type-1 `.mid` file locked to `groove.bpm`, key, and swing ratio."""
    tpq = 480
    step_ticks = tpq // 4  # 16th note = 120 ticks
    swing_offset = round(((groove.swing_ratio_pct - 50.0) / 50.0) * step_ticks * 0.6)
    tempo_us = round(60_000_000.0 / groove.bpm)

    # Track 0: tempo meta track
    meta_track = _build_midi_track([(0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big"))])

    # Track 1: drums (channel 10 -> 0x99 / 0x89)
    drum_events: list[tuple[int, bytes]] = []
    # Track 2: bassline (channel 1 -> 0x90 / 0x80)
    bass_events: list[tuple[int, bytes]] = []
    # Track 3: chord stabs (channel 2 -> 0x91 / 0x81)
    chord_events: list[tuple[int, bytes]] = []

    scale = [0, 3, 5, 7, 10] if groove.is_minor else [0, 2, 4, 7, 9]
    bass_pattern = [0, -1, 0, 1, -1, 3, 2, -1, 0, -1, 4, -1, 3, -1, 1, -1]
    kick_steps = {0, 4, 8, 12} if groove.genre != "uk_garage" else {0, 6, 10}
    snare_steps = {4, 12}

    total_steps = max(16, bars * 16)
    for step in range(total_steps):
        pos_in_bar = step % 16
        tick = step * step_ticks + (swing_offset if (step % 2 == 1) else 0)

        if pos_in_bar in kick_steps:
            drum_events.append((tick, bytes([0x99, 36, 112])))
            drum_events.append((tick + 60, bytes([0x89, 36, 0])))
        if pos_in_bar in snare_steps:
            drum_events.append((tick, bytes([0x99, 38, 104])))
            drum_events.append((tick + 60, bytes([0x89, 38, 0])))
        if pos_in_bar % 2 == 1:
            drum_events.append((tick, bytes([0x99, 42, 82])))
            drum_events.append((tick + 45, bytes([0x89, 42, 0])))

        degree = bass_pattern[pos_in_bar]
        if degree >= 0:
            note = max(24, min(72, groove.root_midi + scale[degree % len(scale)]))
            bass_events.append((tick, bytes([0x90, note, 108])))
            bass_events.append((tick + step_ticks, bytes([0x80, note, 0])))

        if pos_in_bar in (0, 6, 12):
            third = 3 if groove.is_minor else 4
            for interval in (12, 12 + third, 19):
                c_note = max(36, min(96, groove.root_midi + interval))
                chord_events.append((tick, bytes([0x91, c_note, 86])))
                chord_events.append((tick + step_ticks * 2, bytes([0x81, c_note, 0])))

    tracks = [
        meta_track,
        _build_midi_track(drum_events),
        _build_midi_track(bass_events),
        _build_midi_track(chord_events),
    ]
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), tpq)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi_path.write_bytes(header + b"".join(tracks))
    return midi_path


def render_symbolic_club_arrangement(
    output_dir: Path,
    *,
    genre: TargetGenre,
    creative_prompt: str = "",
    target_bpm: float | None = None,
    target_key_camelot: str | None = None,
    target_swing_ratio: float | None = None,
    cluster_blueprint: str | None = None,
    export_stems_and_midi: bool = True,
    duration_sec: float = 16.0,
    sample_rate: int = 48000,
) -> SymbolicRenderResult:
    """Synthesize a deterministic 48 kHz club arrangement + optional stems & MIDI on CPU."""
    groove = compile_symbolic_groove_params(
        genre,
        creative_prompt=creative_prompt,
        target_bpm=target_bpm,
        target_key_camelot=target_key_camelot,
        target_swing_ratio=target_swing_ratio,
        cluster_blueprint=cluster_blueprint,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    bounded_dur = max(2.0, min(60.0, float(duration_sec)))
    n_samples = round(bounded_dur * sample_rate)
    step_sec = (60.0 / groove.bpm) / 4.0
    swing_sec = ((groove.swing_ratio_pct - 50.0) / 50.0) * step_sec * 0.55

    drums = np.zeros((n_samples, 2), dtype=np.float64)
    bass = np.zeros((n_samples, 2), dtype=np.float64)
    chords = np.zeros((n_samples, 2), dtype=np.float64)

    scale = [0, 3, 5, 7, 10] if groove.is_minor else [0, 2, 4, 7, 9]
    bass_pattern = [0, -1, 0, 1, -1, 3, 2, -1, 0, -1, 4, -1, 3, -1, 1, -1]
    kick_steps = {0, 4, 8, 12} if groove.genre != "uk_garage" else {0, 6, 10}
    snare_steps = {4, 12}

    rng = np.random.default_rng(seed=round(groove.bpm * 100) + groove.root_midi)
    total_steps = math.ceil(bounded_dur / step_sec)

    for step in range(total_steps):
        pos = step % 16
        onset_sec = step * step_sec + (swing_sec if (step % 2 == 1) else 0.0)
        start = round(onset_sec * sample_rate)
        if start >= n_samples:
            break

        if pos in kick_steps:
            length = min(int(0.11 * sample_rate), n_samples - start)
            lt = np.arange(length, dtype=np.float64) / sample_rate
            freq_sweep = 48.0 + 95.0 * np.exp(-lt * 42.0)
            phase = 2.0 * np.pi * np.cumsum(freq_sweep) / sample_rate
            hit = 0.52 * np.exp(-lt * 22.0) * np.sin(phase)
            drums[start : start + length, 0] += hit
            drums[start : start + length, 1] += hit

        if pos in snare_steps:
            length = min(int(0.08 * sample_rate), n_samples - start)
            lt = np.arange(length, dtype=np.float64) / sample_rate
            noise = rng.standard_normal(length) * 0.22 * np.exp(-lt * 34.0)
            body = 0.18 * np.exp(-lt * 30.0) * np.sin(2.0 * np.pi * 195.0 * lt)
            drums[start : start + length, 0] += noise + body
            drums[start : start + length, 1] += noise * 0.92 + body

        if pos % 2 == 1:
            length = min(int(0.035 * sample_rate), n_samples - start)
            lt = np.arange(length, dtype=np.float64) / sample_rate
            hat = rng.standard_normal(length) * 0.09 * np.exp(-lt * 75.0)
            drums[start : start + length, 0] += hat * 1.05
            drums[start : start + length, 1] += hat * 0.95

        degree = bass_pattern[pos]
        if degree >= 0:
            length = min(int(step_sec * 1.45 * sample_rate), n_samples - start)
            lt = np.arange(length, dtype=np.float64) / sample_rate
            freq = _midi_to_hz(groove.root_midi + scale[degree % len(scale)])
            env = np.minimum(1.0, lt / 0.008) * np.exp(-lt * 4.5)
            sub_wave = (
                0.32
                * env
                * (np.sin(2.0 * np.pi * freq * lt) + 0.18 * np.sin(2.0 * np.pi * 2.0 * freq * lt))
            )
            bass[start : start + length, 0] += sub_wave
            bass[start : start + length, 1] += sub_wave

        if pos in (0, 6, 12):
            length = min(int(step_sec * 2.2 * sample_rate), n_samples - start)
            lt = np.arange(length, dtype=np.float64) / sample_rate
            third = 3 if groove.is_minor else 4
            env = np.minimum(1.0, lt / 0.012) * np.exp(-lt * 5.0)
            f1 = _midi_to_hz(groove.root_midi + 12)
            f2 = _midi_to_hz(groove.root_midi + 12 + third)
            f3 = _midi_to_hz(groove.root_midi + 19)
            ch_l = (
                0.10 * env * (np.sin(2.0 * np.pi * f1 * lt) + 0.8 * np.sin(2.0 * np.pi * f2 * lt))
            )
            ch_r = (
                0.10 * env * (np.sin(2.0 * np.pi * f1 * lt) + 0.8 * np.sin(2.0 * np.pi * f3 * lt))
            )
            chords[start : start + length, 0] += ch_l
            chords[start : start + length, 1] += ch_r

    mix = drums + bass + chords
    peak = float(np.max(np.abs(mix)))
    ceiling = 10.0 ** (-1.5 / 20.0)
    if peak > ceiling and peak > 1e-12:
        scale_factor = ceiling / peak
        mix = mix * scale_factor
        drums = drums * scale_factor
        bass = bass * scale_factor
        chords = chords * scale_factor

    mix_wav_path = output_dir / f"symbolic_{genre}_mix.wav"
    sf.write(str(mix_wav_path), mix, sample_rate, subtype="PCM_24", format="WAV")

    stem_paths: dict[str, Path] = {}
    midi_path: Path | None = None
    if export_stems_and_midi:
        for stem_name, stem_audio in (("drums", drums), ("bass", bass), ("chords", chords)):
            stem_file = output_dir / f"symbolic_{genre}_{stem_name}.wav"
            sf.write(str(stem_file), stem_audio, sample_rate, subtype="PCM_24", format="WAV")
            stem_paths[stem_name] = stem_file

        bars = max(4, round(bounded_dur / (4.0 * 60.0 / groove.bpm)))
        midi_path = write_groove_midi(
            output_dir / f"symbolic_{genre}.mid",
            groove,
            bars=bars,
        )

    return SymbolicRenderResult(
        mix_wav_path=mix_wav_path,
        midi_path=midi_path,
        stem_paths=stem_paths,
        groove=groove,
        duration_sec=round(float(n_samples) / float(sample_rate), 3),
        sample_rate=sample_rate,
    )
