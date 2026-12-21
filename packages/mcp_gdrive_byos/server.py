"""Typed MCP tool handlers for Google Drive BYOS + Backblaze B2 staging."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from packages.contracts import TargetGenre, TrackManifest
from packages.mcp_gdrive_byos.b2_staging import B2StagingClient
from packages.mcp_gdrive_byos.drive_client import (
    GoogleDriveBYOSClient,
    RightsAttestationError,
    enforce_rights_attestation,
)
from packages.mcp_gdrive_byos.scratch import ScratchWorkspace


class GDriveBYOSMCPServer:
    """MCP server exposing Google Drive BYOS ingestion, B2 staging, and `/Output` export."""

    def __init__(
        self,
        drive_client: GoogleDriveBYOSClient,
        b2_client: B2StagingClient,
        *,
        scratch_base_dir: Path | None = None,
    ) -> None:
        self._drive = drive_client
        self._b2 = b2_client
        self._scratch_base_dir = scratch_base_dir

    @staticmethod
    def tool_definitions() -> list[dict[str, str]]:
        """Return MCP tool registry metadata for discovery."""
        return [
            {
                "name": "gdrive_list_input_tracks",
                "description": "List audio tracks currently queued in Google Drive /Input.",
            },
            {
                "name": "gdrive_ingest_track_to_b2",
                "description": (
                    "Enforce rights attestation, download a Drive /Input track into isolated "
                    "scratch, stage it to Backblaze B2, and return a validated TrackManifest."
                ),
            },
            {
                "name": "b2_stage_stems",
                "description": "Upload separated stem WAVs for a track into Backblaze B2.",
            },
            {
                "name": "gdrive_publish_output",
                "description": (
                    "Upload a mastered audio deliverable to Google Drive /Output after verifying "
                    "TrackManifest rights attestation."
                ),
            },
        ]

    def list_input_tracks(self, *, folder_id: str | None = None) -> list[dict[str, Any]]:
        """List available audio tracks in Google Drive `/Input`."""
        return [asdict(entry) for entry in self._drive.list_input_tracks(folder_id=folder_id)]

    def list_reference_tracks(
        self,
        *,
        folder_id: str | None = None,
        create_if_missing: bool = True,
    ) -> list[dict[str, Any]]:
        """List available reference tracks in Google Drive `/References`."""
        return [
            asdict(entry)
            for entry in self._drive.list_reference_tracks(
                folder_id=folder_id,
                create_if_missing=create_if_missing,
            )
        ]

    def ingest_track_to_b2(
        self,
        *,
        source_drive_file_id: str,
        original_filename: str,
        target_genre: TargetGenre,
        duration_sec: float,
        rights_attestation_confirmed: bool,
        sample_rate: int = 48000,
        is_private_unreleased: bool = True,
        output_version: int = 1,
        track_id: UUID | None = None,
    ) -> TrackManifest:
        """Download a track from Drive `/Input` into ephemeral scratch and stage it to B2."""
        if rights_attestation_confirmed is not True:
            raise RightsAttestationError(
                "Track ingestion refused: rights_attestation_confirmed must be True"
            )

        resolved_track_id = track_id or uuid4()
        staging_b2_key = f"staging/{resolved_track_id}/{original_filename}"

        with ScratchWorkspace(resolved_track_id, base_dir=self._scratch_base_dir) as workspace:
            local_input = workspace.path("input", original_filename)
            downloaded_path, sha256_hex = self._drive.download_track(
                source_drive_file_id,
                local_input,
                rights_attestation_confirmed=rights_attestation_confirmed,
            )
            self._b2.upload_file(
                downloaded_path,
                staging_b2_key,
                metadata={
                    "track_id": str(resolved_track_id),
                    "source_sha256": sha256_hex,
                },
            )

        return TrackManifest(
            track_id=resolved_track_id,
            source_drive_file_id=source_drive_file_id,
            source_sha256=sha256_hex,
            original_filename=original_filename,
            staging_b2_key=staging_b2_key,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            rights_attestation_confirmed=rights_attestation_confirmed,
            is_private_unreleased=is_private_unreleased,
            target_genre=target_genre,
            output_version=output_version,
        )

    def stage_stems_to_b2(
        self,
        track_id: UUID,
        stem_paths: Mapping[str, Path],
    ) -> dict[str, str]:
        """Stage separated stem files in Backblaze B2."""
        return self._b2.upload_stems(stem_paths, track_id)

    def publish_output_to_drive(
        self,
        manifest: TrackManifest,
        local_output_path: Path,
        *,
        output_folder_id: str | None = None,
        remote_name: str | None = None,
    ) -> dict[str, Any]:
        """Upload a mastered deliverable to Google Drive `/Output`."""
        verified_manifest = enforce_rights_attestation(manifest)
        entry = self._drive.upload_output(
            local_output_path,
            output_folder_id=output_folder_id,
            remote_name=remote_name,
            manifest=verified_manifest,
        )
        return asdict(entry)

    def publish_shortlist_to_drive(
        self,
        manifest: TrackManifest,
        local_output_path: Path,
        *,
        shortlist_folder_id: str | None = None,
        remote_name: str | None = None,
    ) -> dict[str, Any]:
        """Upload a winning autopilot master to Google Drive `Audio-swarm/Shortlist`."""
        verified_manifest = enforce_rights_attestation(manifest)
        entry = self._drive.upload_shortlist(
            local_output_path,
            shortlist_folder_id=shortlist_folder_id,
            remote_name=remote_name,
            manifest=verified_manifest,
        )
        return asdict(entry)
