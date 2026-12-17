"""Serato GEOB binary tag encoding/decoding and ID3 tagging for AIFF/WAV/MP3 files."""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mutagen.aiff import AIFF
from mutagen.id3 import COMM, GEOB, TBPM, TKEY, TXXX
from mutagen.mp3 import MP3
from mutagen.wave import WAVE

from packages.contracts import DJMetadataPlan, HotCue

SERATO_MARKERS2_DESC = "Serato Markers2"
SERATO_BEATGRID_DESC = "Serato BeatGrid"
SERATO_AUTOTAGS_DESC = "Serato Autotags"
VERSION_COMMENT_DESC = "AudioSwarmVersion"
VERSION_TXXX_DESC = "AUDIO_SWARM_VERSION"
HOTCUES_TXXX_DESC = "AUDIO_SWARM_HOTCUES"
SERATO_MIME_TYPE = "application/octet-stream"


@dataclass(frozen=True)
class BeatGridMarker:
    """Non-terminal Serato BeatGrid tempo anchor."""

    position_sec: float
    beats_till_next: int


@dataclass(frozen=True)
class SeratoBeatGrid:
    """Decoded Serato BeatGrid metadata."""

    bpm: float
    downbeat_sec: float = 0.0
    non_terminal_markers: list[BeatGridMarker] = field(default_factory=list)


@dataclass(frozen=True)
class SeratoAutotags:
    """Decoded Serato Autotags metadata."""

    bpm: float
    autogain_db: float = 0.0
    gain_db: float = 0.0


@dataclass(frozen=True)
class DecodedDJMetadata:
    """Complete DJ metadata decoded from an audio file's ID3 and Serato GEOB frames."""

    bpm: float | None
    key_camelot: str | None
    version_hash: str | None
    hotcues: list[HotCue]
    bpm_locked: bool
    beatgrid: SeratoBeatGrid | None
    autotags: SeratoAutotags | None


def _hex_to_rgb_bytes(rgb_hex: str) -> bytes:
    cleaned = rgb_hex.lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected #RRGGBB hex color, got '{rgb_hex}'")
    return bytes.fromhex(cleaned)


def _rgb_bytes_to_hex(rgb: bytes) -> str:
    if len(rgb) != 3:
        raise ValueError(f"Expected 3 RGB bytes, got {len(rgb)}")
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def encode_serato_markers2(
    hotcues: Sequence[HotCue],
    *,
    bpm_lock: bool = True,
) -> bytes:
    """Encode hotcues (0-7) and BPM lock state into a `Serato Markers2` GEOB payload."""
    inner = bytearray(b"\x01\x01")

    for cue in sorted(hotcues, key=lambda c: c.index):
        rgb = _hex_to_rgb_bytes(cue.rgb_hex)
        label_bytes = cue.label.encode("utf-8")
        entry_payload = (
            b"\x00"
            + struct.pack(">BI", cue.index, cue.time_ms)
            + b"\x00"
            + rgb
            + b"\x00\x00"
            + label_bytes
            + b"\x00"
        )
        inner.extend(b"CUE\x00")
        inner.extend(struct.pack(">I", len(entry_payload)))
        inner.extend(entry_payload)

    lock_payload = b"\x01" if bpm_lock else b"\x00"
    inner.extend(b"BPMLOCK\x00")
    inner.extend(struct.pack(">I", len(lock_payload)))
    inner.extend(lock_payload)
    inner.append(0x00)

    b64_raw = base64.b64encode(bytes(inner)).decode("ascii")
    # Serato wraps base64 lines at 72 chars with LF newlines
    wrapped = "\n".join(b64_raw[i : i + 72] for i in range(0, len(b64_raw), 72))
    return b"\x01\x01" + wrapped.encode("ascii")


def decode_serato_markers2(payload: bytes) -> tuple[list[HotCue], bool]:
    """Decode a `Serato Markers2` GEOB payload into `(hotcues, bpm_locked)`."""
    if len(payload) < 2 or payload[:2] != b"\x01\x01":
        raise ValueError("Invalid Serato Markers2 outer header")

    b64_clean = b"".join(payload[2:].split())
    padding_needed = (-len(b64_clean)) % 4
    inner = base64.b64decode(b64_clean + (b"=" * padding_needed))

    if len(inner) < 2 or inner[:2] != b"\x01\x01":
        raise ValueError("Invalid Serato Markers2 inner header")

    pos = 2
    hotcues: list[HotCue] = []
    bpm_locked = False

    while pos < len(inner):
        if inner[pos] == 0:
            break
        nul_idx = inner.find(b"\x00", pos)
        if nul_idx == -1:
            break
        entry_type = inner[pos:nul_idx].decode("utf-8", errors="replace")
        pos = nul_idx + 1
        if pos + 4 > len(inner):
            raise ValueError(f"Truncated length for Serato Markers2 entry '{entry_type}'")
        entry_len = struct.unpack(">I", inner[pos : pos + 4])[0]
        pos += 4
        if pos + entry_len > len(inner):
            raise ValueError(f"Truncated payload for Serato Markers2 entry '{entry_type}'")
        entry_data = inner[pos : pos + entry_len]
        pos += entry_len

        if entry_type == "CUE":
            if len(entry_data) < 13:
                raise ValueError("Truncated Serato CUE entry")
            index, time_ms = struct.unpack(">BI", entry_data[1:6])
            rgb_hex = _rgb_bytes_to_hex(entry_data[7:10])
            label_raw = entry_data[12:]
            label_end = label_raw.find(b"\x00")
            label_bytes = label_raw[:label_end] if label_end != -1 else label_raw
            label = label_bytes.decode("utf-8")
            hotcues.append(HotCue(index=index, time_ms=time_ms, rgb_hex=rgb_hex, label=label))
        elif entry_type == "BPMLOCK" and len(entry_data) >= 1:
            bpm_locked = entry_data[0] != 0

    return sorted(hotcues, key=lambda c: c.index), bpm_locked


def encode_serato_beatgrid(
    bpm: float,
    downbeat_sec: float = 0.0,
    *,
    non_terminal_markers: Sequence[BeatGridMarker] = (),
) -> bytes:
    """Encode BPM and beatgrid markers into a `Serato BeatGrid` GEOB payload."""
    if bpm <= 0.0:
        raise ValueError("bpm must be positive")
    if downbeat_sec < 0.0:
        raise ValueError("downbeat_sec must be non-negative")

    total_markers = len(non_terminal_markers) + 1
    out = bytearray(b"\x01\x00")
    out.extend(struct.pack(">I", total_markers))

    for marker in non_terminal_markers:
        out.extend(struct.pack(">fI", float(marker.position_sec), int(marker.beats_till_next)))

    out.extend(struct.pack(">ff", float(downbeat_sec), float(bpm)))
    out.append(0x00)
    return bytes(out)


def decode_serato_beatgrid(payload: bytes) -> SeratoBeatGrid:
    """Decode a `Serato BeatGrid` GEOB payload."""
    if len(payload) < 15 or payload[:2] != b"\x01\x00":
        raise ValueError("Invalid Serato BeatGrid header")

    total_markers = struct.unpack(">I", payload[2:6])[0]
    if total_markers < 1:
        raise ValueError("Serato BeatGrid must contain at least one terminal marker")

    expected_min_len = 6 + (total_markers * 8)
    if len(payload) < expected_min_len:
        raise ValueError("Truncated Serato BeatGrid payload")

    pos = 6
    non_terminal: list[BeatGridMarker] = []
    for _ in range(total_markers - 1):
        marker_pos, beats_till_next = struct.unpack(">fI", payload[pos : pos + 8])
        non_terminal.append(
            BeatGridMarker(
                position_sec=round(float(marker_pos), 6), beats_till_next=beats_till_next
            )
        )
        pos += 8

    downbeat_sec, bpm = struct.unpack(">ff", payload[pos : pos + 8])
    return SeratoBeatGrid(
        bpm=round(float(bpm), 4),
        downbeat_sec=round(float(downbeat_sec), 6),
        non_terminal_markers=non_terminal,
    )


def encode_serato_autotags(
    bpm: float,
    *,
    autogain_db: float = 0.0,
    gain_db: float = 0.0,
) -> bytes:
    """Encode BPM and auto-gain floats into a `Serato Autotags` GEOB payload."""
    if bpm <= 0.0:
        raise ValueError("bpm must be positive")
    parts = [
        f"{bpm:.2f}".encode("ascii"),
        f"{autogain_db:.3f}".encode("ascii"),
        f"{gain_db:.3f}".encode("ascii"),
    ]
    return b"\x01\x01" + b"\x00".join(parts) + b"\x00"


def decode_serato_autotags(payload: bytes) -> SeratoAutotags:
    """Decode a `Serato Autotags` GEOB payload."""
    if len(payload) < 5 or payload[:2] != b"\x01\x01":
        raise ValueError("Invalid Serato Autotags header")
    fields = payload[2:].split(b"\x00")
    if len(fields) < 3:
        raise ValueError("Incomplete Serato Autotags fields")
    return SeratoAutotags(
        bpm=float(fields[0].decode("ascii")),
        autogain_db=float(fields[1].decode("ascii")),
        gain_db=float(fields[2].decode("ascii")),
    )


def _open_mutagen_file(audio_path: Path) -> Any:
    suffix = audio_path.suffix.lower()
    if suffix in (".aif", ".aiff"):
        return AIFF(str(audio_path))  # type: ignore[no-untyped-call]
    if suffix == ".wav":
        return WAVE(str(audio_path))  # type: ignore[no-untyped-call]
    if suffix == ".mp3":
        return MP3(str(audio_path))  # type: ignore[no-untyped-call]
    raise ValueError(f"Unsupported audio format for Serato ID3 tagging: '{suffix}'")


def write_dj_metadata_tags(
    audio_path: Path,
    plan: DJMetadataPlan,
    *,
    downbeat_sec: float = 0.0,
    autogain_db: float = 0.0,
    gain_db: float = 0.0,
    bpm_lock: bool = True,
    key_musical: str | None = None,
    hotcues_summary: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Write standard ID3 tags and Serato GEOB frames for a `DJMetadataPlan`."""
    audio = _open_mutagen_file(audio_path)
    if audio.tags is None:
        audio.add_tags()
    tags = audio.tags

    # Standard ID3 BPM, Key, and version-hash comment/TXXX tags
    tags.delall("TBPM")
    tags.add(TBPM(encoding=3, text=[f"{plan.bpm:.2f}"]))  # type: ignore[no-untyped-call]

    tags.delall("TKEY")
    tags.add(TKEY(encoding=3, text=[plan.key_camelot]))  # type: ignore[no-untyped-call]

    tags.delall(f"TXXX:{VERSION_TXXX_DESC}")
    tags.add(
        TXXX(encoding=3, desc=VERSION_TXXX_DESC, text=[plan.version_hash])  # type: ignore[no-untyped-call]
    )

    if key_musical is not None:
        tags.delall("TXXX:MUSICAL_KEY")
        tags.add(
            TXXX(encoding=3, desc="MUSICAL_KEY", text=[key_musical])  # type: ignore[no-untyped-call]
        )

    written_hotcues: list[dict[str, Any]] = []
    if hotcues_summary is not None:
        for item in hotcues_summary:
            written_hotcues.append(
                {
                    "name": str(item.get("name", item.get("label", "Cue"))),
                    "position_ms": int(item.get("position_ms", item.get("time_ms", 0))),
                    "bar_index": int(item.get("bar_index", 0)),
                    "color_hex": str(item.get("color_hex", item.get("rgb_hex", "#00CCFF"))),
                }
            )
    else:
        for cue in sorted(plan.hotcues, key=lambda c: c.index):
            written_hotcues.append(
                {
                    "name": cue.label,
                    "position_ms": int(cue.time_ms),
                    "bar_index": 0,
                    "color_hex": cue.rgb_hex,
                }
            )

    if written_hotcues:
        tags.delall(f"TXXX:{HOTCUES_TXXX_DESC}")
        tags.add(
            TXXX(  # type: ignore[no-untyped-call]
                encoding=3,
                desc=HOTCUES_TXXX_DESC,
                text=[json.dumps(written_hotcues, separators=(",", ":"))],
            )
        )

    tags.delall(f"COMM:{VERSION_COMMENT_DESC}")
    tags.add(
        COMM(  # type: ignore[no-untyped-call]
            encoding=3,
            lang="eng",
            desc=VERSION_COMMENT_DESC,
            text=[f"audio-swarm:{plan.version_hash}"],
        )
    )

    # Serato GEOB frames
    geob_payloads = (
        (SERATO_MARKERS2_DESC, encode_serato_markers2(plan.hotcues, bpm_lock=bpm_lock)),
        (SERATO_BEATGRID_DESC, encode_serato_beatgrid(plan.bpm, downbeat_sec=downbeat_sec)),
        (
            SERATO_AUTOTAGS_DESC,
            encode_serato_autotags(plan.bpm, autogain_db=autogain_db, gain_db=gain_db),
        ),
    )
    for desc, data in geob_payloads:
        tags.delall(f"GEOB:{desc}")
        tags.add(
            GEOB(encoding=0, mime=SERATO_MIME_TYPE, desc=desc, data=data)  # type: ignore[no-untyped-call]
        )

    audio.save()
    return written_hotcues


def read_dj_metadata_tags(audio_path: Path) -> DecodedDJMetadata:
    """Decode standard ID3 tags and Serato GEOB frames from an AIFF/WAV/MP3 file."""
    audio = _open_mutagen_file(audio_path)
    tags = audio.tags
    if tags is None:
        return DecodedDJMetadata(
            bpm=None,
            key_camelot=None,
            version_hash=None,
            hotcues=[],
            bpm_locked=False,
            beatgrid=None,
            autotags=None,
        )

    bpm_frames = tags.getall("TBPM")
    bpm = float(str(bpm_frames[0].text[0])) if bpm_frames and bpm_frames[0].text else None

    key_frames = tags.getall("TKEY")
    key_camelot = str(key_frames[0].text[0]) if key_frames and key_frames[0].text else None

    version_hash: str | None = None
    txxx_frames = tags.getall(f"TXXX:{VERSION_TXXX_DESC}")
    if txxx_frames and txxx_frames[0].text:
        version_hash = str(txxx_frames[0].text[0])
    else:
        for comm in tags.getall("COMM"):
            if comm.desc == VERSION_COMMENT_DESC and comm.text:
                text_val = str(comm.text[0])
                version_hash = text_val.removeprefix("audio-swarm:")
                break

    hotcues: list[HotCue] = []
    bpm_locked = False
    beatgrid: SeratoBeatGrid | None = None
    autotags: SeratoAutotags | None = None

    for geob in tags.getall("GEOB"):
        if geob.desc == SERATO_MARKERS2_DESC:
            hotcues, bpm_locked = decode_serato_markers2(bytes(geob.data))
        elif geob.desc == SERATO_BEATGRID_DESC:
            beatgrid = decode_serato_beatgrid(bytes(geob.data))
        elif geob.desc == SERATO_AUTOTAGS_DESC:
            autotags = decode_serato_autotags(bytes(geob.data))

    return DecodedDJMetadata(
        bpm=bpm,
        key_camelot=key_camelot,
        version_hash=version_hash,
        hotcues=hotcues,
        bpm_locked=bpm_locked,
        beatgrid=beatgrid,
        autotags=autotags,
    )
