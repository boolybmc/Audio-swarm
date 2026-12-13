"""AIFF/WAV container validator and metadata sanitizer for Serato/djay safety."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from mutagen.aiff import AIFF
from mutagen.wave import WAVE

ALLOWED_CLUB_SAMPLE_RATES: tuple[int, ...] = (44100, 48000, 88200, 96000)


class ContainerSanitizationError(ValueError):
    """Raised when an AIFF/WAV file fails structural header or PCM validation."""


@dataclass(frozen=True)
class SanitizationReport:
    """Summary of container validation and metadata frame cleanup."""

    output_path: Path
    container_format: str
    sample_rate: int
    channels: int
    num_frames: int
    duration_sec: float
    removed_frame_keys: list[str]
    preserved_frame_keys: list[str]


def _validate_container_header(audio_path: Path) -> str:
    header = audio_path.read_bytes()[:12]
    if len(header) < 12:
        raise ContainerSanitizationError(f"Truncated audio container header: {audio_path}")

    suffix = audio_path.suffix.lower()
    if suffix == ".wav":
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ContainerSanitizationError(
                f"Invalid RIFF/WAVE header in '{audio_path.name}': {header[:12]!r}"
            )
        return "WAV"

    if suffix in (".aif", ".aiff"):
        if header[:4] != b"FORM" or header[8:12] not in (b"AIFF", b"AIFC"):
            raise ContainerSanitizationError(
                f"Invalid FORM/AIFF header in '{audio_path.name}': {header[:12]!r}"
            )
        return "AIFF"

    raise ContainerSanitizationError(
        f"Unsupported container format '{suffix}'; expected .wav, .aif, or .aiff"
    )


def _is_valid_id3_frame(frame: Any) -> bool:
    frame_id = str(getattr(frame, "FrameID", ""))
    if not frame_id:
        return False
    if frame_id == "GEOB":
        desc = getattr(frame, "desc", "")
        data = getattr(frame, "data", b"")
        return bool(desc) and isinstance(data, (bytes, bytearray)) and len(data) > 0
    if frame_id in ("TBPM", "TKEY", "TIT2", "TPE1", "TALB", "TCON"):
        text = getattr(frame, "text", [])
        if not text:
            return False
        first = str(text[0]).strip()
        if not first:
            return False
        if frame_id == "TBPM":
            try:
                return float(first) > 0.0
            except ValueError:
                return False
        return True
    if frame_id in ("COMM", "TXXX"):
        text = getattr(frame, "text", [])
        return bool(text) and any(str(t).strip() for t in text)
    return False


def _collect_clean_frames(
    audio_path: Path,
    container_format: str,
) -> tuple[list[tuple[str, Any]], list[str]]:
    """Inspect existing ID3 frames, dropping corrupt, empty, or duplicate keys."""
    try:
        mutagen_obj: Any = (
            AIFF(str(audio_path))  # type: ignore[no-untyped-call]
            if container_format == "AIFF"
            else WAVE(str(audio_path))  # type: ignore[no-untyped-call]
        )
    except Exception:
        return [], ["<corrupt_id3_header>"]

    tags = mutagen_obj.tags
    if tags is None:
        return [], []

    preserved: list[tuple[str, Any]] = []
    removed: list[str] = []
    seen_keys: set[str] = set()

    for key, frame in list(tags.items()):
        # Handle duplicate frame lists if any exist under a single key or duplicate desc
        canonical_key = str(key)
        if canonical_key in seen_keys:
            removed.append(canonical_key)
            continue
        if not _is_valid_id3_frame(frame):
            removed.append(canonical_key)
            continue
        seen_keys.add(canonical_key)
        preserved.append((canonical_key, frame))

    return preserved, removed


def sanitize_audio_container(
    input_path: Path,
    output_path: Path | None = None,
    *,
    strip_all_metadata: bool = False,
    allowed_sample_rates: tuple[int, ...] = ALLOWED_CLUB_SAMPLE_RATES,
) -> SanitizationReport:
    """Validate PCM/header integrity, rewrite a clean RIFF/AIFF container, and prune bad frames."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    container_format = _validate_container_header(input_path)
    target_path = output_path if output_path is not None else input_path

    # Read & validate PCM audio
    try:
        info = sf.info(str(input_path))
        pcm_data, sample_rate = sf.read(str(input_path), dtype="float64", always_2d=True)
    except Exception as exc:
        raise ContainerSanitizationError(f"Failed to decode PCM from {input_path}: {exc}") from exc

    sr = int(sample_rate)
    if sr <= 0 or (allowed_sample_rates and sr not in allowed_sample_rates):
        raise ContainerSanitizationError(
            f"Unsupported sample rate {sr} Hz; allowed: {allowed_sample_rates}"
        )

    audio = np.asarray(pcm_data, dtype=np.float64)
    if audio.shape[0] == 0 or audio.shape[1] not in (1, 2):
        raise ContainerSanitizationError(
            f"Invalid audio shape {audio.shape}; expected non-empty mono or stereo PCM"
        )
    if not np.all(np.isfinite(audio)):
        raise ContainerSanitizationError("Audio contains NaN or infinite sample values")

    preserved_frames, removed_keys = _collect_clean_frames(input_path, container_format)
    if strip_all_metadata:
        removed_keys.extend(key for key, _ in preserved_frames)
        preserved_frames = []

    subtype = str(info.subtype) if str(info.subtype) in ("PCM_16", "PCM_24") else "PCM_24"
    sf_format = "AIFF" if container_format == "AIFF" else "WAV"

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio_swarm_sanitize_"))
    try:
        tmp_file = tmp_dir / f"sanitized{target_path.suffix.lower()}"
        sf.write(str(tmp_file), audio, sr, subtype=subtype, format=sf_format)

        if preserved_frames:
            rewritten: Any = (
                AIFF(str(tmp_file))  # type: ignore[no-untyped-call]
                if container_format == "AIFF"
                else WAVE(str(tmp_file))  # type: ignore[no-untyped-call]
            )
            if rewritten.tags is None:
                rewritten.add_tags()
            for _, frame in preserved_frames:
                rewritten.tags.add(frame)
            rewritten.save()

        shutil.move(str(tmp_file), str(target_path))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return SanitizationReport(
        output_path=target_path,
        container_format=container_format,
        sample_rate=sr,
        channels=int(audio.shape[1]),
        num_frames=int(audio.shape[0]),
        duration_sec=round(float(audio.shape[0]) / float(sr), 4),
        removed_frame_keys=removed_keys,
        preserved_frame_keys=[key for key, _ in preserved_frames],
    )
