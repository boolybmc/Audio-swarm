"""Typed MCP tool handlers for Serato/djay metadata tagging and container sanitization."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from packages.contracts import DJMetadataPlan, DSPAnalysisReport, ExportFormat, HotCue, SegmentLabel
from packages.mcp_dj_metadata_bridge.sanitizer import sanitize_audio_container
from packages.mcp_dj_metadata_bridge.serato_tags import (
    read_dj_metadata_tags,
    write_dj_metadata_tags,
)

_SEGMENT_COLORS: dict[SegmentLabel, str] = {
    "intro": "#00CCFF",
    "verse": "#3366FF",
    "build": "#FFAA00",
    "drop": "#FF2222",
    "break": "#AA44FF",
    "outro": "#00CC66",
}


class DJMetadataBridgeMCPServer:
    """MCP tool server for Serato GEOB metadata tagging and AIFF/WAV sanitization."""

    @staticmethod
    def tool_definitions() -> list[dict[str, str]]:
        return [
            {
                "name": "dj_build_metadata_plan",
                "description": (
                    "Convert a DSPAnalysisReport into a color-coded DJMetadataPlan with "
                    "up to 8 Serato hotcues, BPM, Camelot key, and version hash."
                ),
            },
            {
                "name": "dj_sanitize_and_tag_audio",
                "description": (
                    "Sanitize an AIFF/WAV container and write Serato Markers2, BeatGrid, "
                    "Autotags, TBPM, TKEY, and version-hash ID3 metadata."
                ),
            },
            {
                "name": "dj_inspect_metadata_tags",
                "description": (
                    "Decode Serato GEOB and standard ID3 tags from an AIFF/WAV/MP3 file."
                ),
            },
        ]

    @staticmethod
    def build_metadata_plan_from_analysis(
        report: DSPAnalysisReport,
        *,
        version_hash: str,
        export_formats: list[ExportFormat] | None = None,
    ) -> DJMetadataPlan:
        """Build a validated `DJMetadataPlan` from a `DSPAnalysisReport`."""
        hotcues: list[HotCue] = []
        for idx, segment in enumerate(report.structural_segments[:8]):
            hotcues.append(
                HotCue(
                    index=idx,
                    time_ms=round(segment.start_sec * 1000.0),
                    rgb_hex=_SEGMENT_COLORS[segment.label],
                    label=f"{segment.label.upper()} ({segment.start_bar}b)",
                )
            )

        formats: list[ExportFormat] = (
            list(export_formats) if export_formats is not None else ["aiff", "wav"]
        )
        return DJMetadataPlan(
            bpm=report.bpm,
            key_camelot=report.key_camelot,
            hotcues=hotcues,
            export_formats=formats,
            version_hash=version_hash,
        )

    @staticmethod
    def sanitize_and_tag_audio(
        audio_path: Path,
        plan: DJMetadataPlan,
        *,
        report: DSPAnalysisReport | None = None,
        output_path: Path | None = None,
        autogain_db: float = 0.0,
        bpm_lock: bool = True,
    ) -> dict[str, Any]:
        """Sanitize an AIFF/WAV file, write Serato + ID3 tags, and verify round-trip decoding."""
        sanitization = sanitize_audio_container(audio_path, output_path=output_path)
        downbeat_sec = report.downbeat_sec if report is not None else 0.0
        key_musical = report.key_musical if report is not None else None

        write_dj_metadata_tags(
            sanitization.output_path,
            plan,
            downbeat_sec=downbeat_sec,
            autogain_db=autogain_db,
            bpm_lock=bpm_lock,
            key_musical=key_musical,
        )
        decoded = read_dj_metadata_tags(sanitization.output_path)
        return {
            "sanitization": asdict(sanitization),
            "decoded_tags": {
                "bpm": decoded.bpm,
                "key_camelot": decoded.key_camelot,
                "version_hash": decoded.version_hash,
                "bpm_locked": decoded.bpm_locked,
                "hotcues": [cue.model_dump() for cue in decoded.hotcues],
                "beatgrid": asdict(decoded.beatgrid) if decoded.beatgrid is not None else None,
                "autotags": asdict(decoded.autotags) if decoded.autotags is not None else None,
            },
        }

    @staticmethod
    def inspect_dj_tags(audio_path: Path) -> dict[str, Any]:
        """Decode and return all Serato GEOB and standard ID3 metadata from an audio file."""
        decoded = read_dj_metadata_tags(audio_path)
        return {
            "bpm": decoded.bpm,
            "key_camelot": decoded.key_camelot,
            "version_hash": decoded.version_hash,
            "bpm_locked": decoded.bpm_locked,
            "hotcues": [cue.model_dump() for cue in decoded.hotcues],
            "beatgrid": asdict(decoded.beatgrid) if decoded.beatgrid is not None else None,
            "autotags": asdict(decoded.autotags) if decoded.autotags is not None else None,
        }
