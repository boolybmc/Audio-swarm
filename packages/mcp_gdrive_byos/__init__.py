"""OAuth2 Google Drive BYOS, Backblaze B2 staging, and scratch workspace MCP package."""

from packages.mcp_gdrive_byos.b2_staging import B2Config, B2StagingClient
from packages.mcp_gdrive_byos.drive_client import (
    DEFAULT_DRIVE_SCOPES,
    DEFAULT_ROOT_FOLDER_NAME,
    DriveAuthError,
    DriveFileEntry,
    DriveLockFileForbiddenError,
    GoogleDriveBYOSClient,
    RightsAttestationError,
    enforce_rights_attestation,
    load_oauth_credentials,
    load_oauth_credentials_from_env,
    run_interactive_oauth_flow,
)
from packages.mcp_gdrive_byos.scratch import ScratchWorkspace, scratch_workspace
from packages.mcp_gdrive_byos.server import GDriveBYOSMCPServer

__all__ = [
    "DEFAULT_DRIVE_SCOPES",
    "DEFAULT_ROOT_FOLDER_NAME",
    "B2Config",
    "B2StagingClient",
    "DriveAuthError",
    "DriveFileEntry",
    "DriveLockFileForbiddenError",
    "GDriveBYOSMCPServer",
    "GoogleDriveBYOSClient",
    "RightsAttestationError",
    "ScratchWorkspace",
    "enforce_rights_attestation",
    "load_oauth_credentials",
    "load_oauth_credentials_from_env",
    "run_interactive_oauth_flow",
    "scratch_workspace",
]
