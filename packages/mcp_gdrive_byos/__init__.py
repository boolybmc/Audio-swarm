"""OAuth2 Google Drive BYOS, Backblaze B2 staging, and scratch workspace MCP package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_EXPORT_MAP: dict[str, str] = {
    "DEFAULT_DRIVE_SCOPES": "packages.mcp_gdrive_byos.drive_client",
    "DEFAULT_ROOT_FOLDER_NAME": "packages.mcp_gdrive_byos.drive_client",
    "B2Config": "packages.mcp_gdrive_byos.b2_staging",
    "B2StagingClient": "packages.mcp_gdrive_byos.b2_staging",
    "DriveAuthError": "packages.mcp_gdrive_byos.drive_client",
    "DriveFileEntry": "packages.mcp_gdrive_byos.drive_client",
    "DriveLockFileForbiddenError": "packages.mcp_gdrive_byos.drive_client",
    "GDriveBYOSMCPServer": "packages.mcp_gdrive_byos.server",
    "GoogleDriveBYOSClient": "packages.mcp_gdrive_byos.drive_client",
    "RightsAttestationError": "packages.mcp_gdrive_byos.drive_client",
    "ScratchWorkspace": "packages.mcp_gdrive_byos.scratch",
    "enforce_rights_attestation": "packages.mcp_gdrive_byos.drive_client",
    "load_oauth_credentials": "packages.mcp_gdrive_byos.drive_client",
    "load_oauth_credentials_from_env": "packages.mcp_gdrive_byos.drive_client",
    "run_interactive_oauth_flow": "packages.mcp_gdrive_byos.drive_client",
    "scratch_workspace": "packages.mcp_gdrive_byos.scratch",
}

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


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
