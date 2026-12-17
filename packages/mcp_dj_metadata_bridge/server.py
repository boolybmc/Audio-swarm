"""Typed MCP tool handlers for Serato/djay metadata tagging and container sanitization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def _normalize_hotcues_for_plan(
    hotcues: Sequence[Any],
) -> tuple[list[HotCue], list[dict[str, Any]]]:
    """Convert `DJHotCue`, `HotCue`, or raw cue dicts into Serato `HotCue` + telemetry dicts."""
    contract_cues: list[HotCue] = []
    summary_cues: list[dict[str, Any]] = []
    for idx, item in enumerate(list(hotcues)[:8]):
        if isinstance(item, HotCue):
            contract_cues.append(item)
            summary_cues.append(
                {
                    "name": item.label,
                    "position_ms": int(item.time_ms),
                    "bar_index": 0,
                    "color_hex": item.rgb_hex,
                }
            )
        elif hasattr(item, "to_dict") and callable(item.to_dict):
            raw = dict(item.to_dict())
            name = str(raw.get("name", f"Cue {idx + 1}"))
            pos_ms = max(0, int(raw.get("position_ms", 0)))
            bar_idx = max(0, int(raw.get("bar_index", 0)))
            color_hex = str(raw.get("color_hex", "#00CCFF"))
            contract_cues.append(HotCue(index=idx, time_ms=pos_ms, rgb_hex=color_hex, label=name))
            summary_cues.append(
                {
                    "name": name,
                    "position_ms": pos_ms,
                    "bar_index": bar_idx,
                    "color_hex": color_hex,
                }
            )
        elif isinstance(item, Mapping):
            name = str(item.get("name", item.get("label", f"Cue {idx + 1}")))
            pos_ms = max(0, int(item.get("position_ms", item.get("time_ms", 0))))
            bar_idx = max(0, int(item.get("bar_index", 0)))
            color_hex = str(item.get("color_hex", item.get("rgb_hex", "#00CCFF")))
            contract_cues.append(HotCue(index=idx, time_ms=pos_ms, rgb_hex=color_hex, label=name))
            summary_cues.append(
                {
                    "name": name,
                    "position_ms": pos_ms,
                    "bar_index": bar_idx,
                    "color_hex": color_hex,
                }
            )
    return contract_cues, summary_cues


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
        hotcues: Sequence[Any] | None = None,
    ) -> DJMetadataPlan:
        """Build a validated `DJMetadataPlan` from a `DSPAnalysisReport` (or Beat This! cues)."""
        resolved_hotcues: list[HotCue] = []
        if hotcues:
            resolved_hotcues, _ = _normalize_hotcues_for_plan(hotcues)
        else:
            for idx, segment in enumerate(report.structural_segments[:8]):
                resolved_hotcues.append(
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
            hotcues=resolved_hotcues,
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
        hotcues: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Sanitize an AIFF/WAV file, write Serato + ID3 tags, and verify round-trip decoding."""
        sanitization = sanitize_audio_container(audio_path, output_path=output_path)
        downbeat_sec = report.downbeat_sec if report is not None else 0.0
        key_musical = report.key_musical if report is not None else None

        active_plan = plan
        hotcues_summary: list[dict[str, Any]] | None = None
        if hotcues:
            contract_cues, hotcues_summary = _normalize_hotcues_for_plan(hotcues)
            active_plan = plan.model_copy(update={"hotcues": contract_cues})

        written_hotcues = write_dj_metadata_tags(
            sanitization.output_path,
            active_plan,
            downbeat_sec=downbeat_sec,
            autogain_db=autogain_db,
            bpm_lock=bpm_lock,
            key_musical=key_musical,
            hotcues_summary=hotcues_summary,
        )
        decoded = read_dj_metadata_tags(sanitization.output_path)
        return {
            "sanitization": asdict(sanitization),
            "hotcues": written_hotcues,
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
