"""OAuth2 Google Drive BYOS client.

Enforces user OAuth2 credentials (never Service Accounts), forbids Drive `.lock`
files, and gates track ingestion/export on `TrackManifest.rights_attestation_confirmed`.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore[import-untyped]
from pydantic import ValidationError

from packages.contracts import TrackManifest

DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
DEFAULT_DRIVE_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive.file",)
DEFAULT_OAUTH_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_ROOT_FOLDER_NAME = "Audio-swarm"
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"


class DriveAuthError(RuntimeError):
    """Raised when Google Drive OAuth2 authentication is invalid or forbidden."""


class RightsAttestationError(PermissionError):
    """Raised when a track lacks explicit rights attestation confirmation."""


class DriveLockFileForbiddenError(ValueError):
    """Raised when a caller attempts to interact with forbidden Drive `.lock` files."""


@dataclass(frozen=True)
class DriveFileEntry:
    """Metadata for a single file stored in Google Drive."""

    file_id: str
    name: str
    mime_type: str
    size_bytes: int | None = None
    md5_checksum: str | None = None
    modified_time: str | None = None
    web_view_link: str | None = None


def _reject_lock_filename(name: str) -> None:
    if name.strip().lower().endswith(".lock"):
        raise DriveLockFileForbiddenError(
            f"Google Drive '.lock' files are forbidden ('{name}'); use Neon Postgres leases instead"
        )


def _reject_service_account_payload(payload: Mapping[str, Any]) -> None:
    cred_type = str(payload.get("type", "")).strip().lower()
    if cred_type == "service_account" or "private_key" in payload:
        raise DriveAuthError(
            "Google Drive Service Account credentials are forbidden; use OAuth2 user credentials"
        )


def _reject_service_account_credentials(credentials: Any) -> None:
    cls_name = type(credentials).__name__.lower()
    cls_module = type(credentials).__module__.lower()
    if (
        "service_account" in cls_module
        or "serviceaccount" in cls_name
        or hasattr(credentials, "service_account_email")
    ):
        raise DriveAuthError(
            "Google Drive Service Account credentials are forbidden; use OAuth2 user credentials"
        )


def load_oauth_credentials(
    *,
    token_path: Path | None = None,
    token_json: str | None = None,
    scopes: Sequence[str] = DEFAULT_DRIVE_SCOPES,
) -> Credentials:
    """Load OAuth2 user credentials from a JSON file or serialized JSON string."""
    if token_path is None and token_json is None:
        raise DriveAuthError("Either token_path or token_json must be provided")

    raw_text = token_json if token_json is not None else token_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DriveAuthError("Invalid OAuth2 token JSON") from exc

    if not isinstance(payload, dict):
        raise DriveAuthError("OAuth2 token payload must be a JSON object")

    _reject_service_account_payload(payload)
    creds: Credentials = Credentials.from_authorized_user_info(payload, scopes=list(scopes))  # type: ignore[no-untyped-call]
    return creds


def load_oauth_credentials_from_env(
    env: Mapping[str, str] | None = None,
    *,
    scopes: Sequence[str] | None = None,
) -> Credentials:
    """Load OAuth2 user credentials from `GDRIVE_*` env vars (never Service Accounts)."""
    source = env if env is not None else os.environ
    client_id = (source.get("GDRIVE_CLIENT_ID") or "").strip()
    client_secret = (source.get("GDRIVE_CLIENT_SECRET") or "").strip()
    refresh_token = (source.get("GDRIVE_REFRESH_TOKEN") or "").strip()
    token_uri = (source.get("GDRIVE_TOKEN_URI") or DEFAULT_OAUTH_TOKEN_URI).strip()

    missing: list[str] = []
    if not client_id:
        missing.append("GDRIVE_CLIENT_ID")
    if not client_secret:
        missing.append("GDRIVE_CLIENT_SECRET")
    if not refresh_token:
        missing.append("GDRIVE_REFRESH_TOKEN")
    if missing:
        raise DriveAuthError(
            f"Missing required Google Drive OAuth2 environment variables: {', '.join(missing)}"
        )

    creds: Credentials = Credentials(  # type: ignore[no-untyped-call]
        token=None,
        refresh_token=refresh_token,
        token_uri=token_uri,
        client_id=client_id,
        client_secret=client_secret,
        scopes=list(scopes) if scopes is not None else None,
    )
    _reject_service_account_credentials(creds)
    return creds


def run_interactive_oauth_flow(
    client_secrets_path: Path,
    *,
    scopes: Sequence[str] = DEFAULT_DRIVE_SCOPES,
    port: int = 0,
) -> Credentials:
    """Run an interactive OAuth2 InstalledAppFlow using a desktop client secret file."""
    payload = json.loads(client_secrets_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DriveAuthError("OAuth2 client secrets file must contain a JSON object")
    _reject_service_account_payload(payload)

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_path), scopes=list(scopes))
    creds: Credentials = flow.run_local_server(port=port)
    _reject_service_account_credentials(creds)
    return creds


def enforce_rights_attestation(
    manifest: TrackManifest | Mapping[str, Any],
) -> TrackManifest:
    """Validate that a TrackManifest has confirmed rights attestation."""
    if isinstance(manifest, TrackManifest):
        if manifest.rights_attestation_confirmed is not True:
            raise RightsAttestationError("TrackManifest rights_attestation_confirmed must be True")
        return manifest

    if manifest.get("rights_attestation_confirmed") is not True:
        raise RightsAttestationError("TrackManifest rights_attestation_confirmed must be True")
    try:
        return TrackManifest.model_validate(manifest)
    except ValidationError as exc:
        raise RightsAttestationError(f"Invalid TrackManifest: {exc}") from exc


class GoogleDriveBYOSClient:
    """OAuth2 Google Drive BYOS client for `/Input` listing, downloads, and `/Output` uploads."""

    def __init__(
        self,
        credentials: Credentials,
        *,
        input_folder_id: str | None = None,
        output_folder_id: str | None = None,
        references_folder_id: str | None = None,
        shortlist_folder_id: str | None = None,
        root_folder_name: str = DEFAULT_ROOT_FOLDER_NAME,
        root_folder_id: str | None = None,
        http_client: httpx.Client | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        _reject_service_account_credentials(credentials)
        self._credentials = credentials
        self._input_folder_id = (input_folder_id or "").strip() or None
        self._output_folder_id = (output_folder_id or "").strip() or None
        self._references_folder_id = (references_folder_id or "").strip() or None
        self._shortlist_folder_id = (shortlist_folder_id or "").strip() or None
        self._root_folder_name = root_folder_name.strip() or DEFAULT_ROOT_FOLDER_NAME
        self._root_folder_id = (root_folder_id or "").strip() or None
        self._owns_client = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(timeout=timeout_sec)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        http_client: httpx.Client | None = None,
        timeout_sec: float = 180.0,
    ) -> GoogleDriveBYOSClient:
        """Create a client from `GDRIVE_*` env vars, auto-resolving folders when IDs are omitted."""
        source = env if env is not None else os.environ
        creds = load_oauth_credentials_from_env(source)
        input_folder_id = (source.get("GDRIVE_INPUT_FOLDER_ID") or "").strip() or None
        output_folder_id = (source.get("GDRIVE_OUTPUT_FOLDER_ID") or "").strip() or None
        references_folder_id = (source.get("GDRIVE_REFERENCES_FOLDER_ID") or "").strip() or None
        shortlist_folder_id = (source.get("GDRIVE_SHORTLIST_FOLDER_ID") or "").strip() or None
        root_folder_name = (
            source.get("GDRIVE_ROOT_FOLDER_NAME") or DEFAULT_ROOT_FOLDER_NAME
        ).strip()
        return cls(
            creds,
            input_folder_id=input_folder_id,
            output_folder_id=output_folder_id,
            references_folder_id=references_folder_id,
            shortlist_folder_id=shortlist_folder_id,
            root_folder_name=root_folder_name or DEFAULT_ROOT_FOLDER_NAME,
            http_client=http_client,
            timeout_sec=timeout_sec,
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _auth_headers(self) -> dict[str, str]:
        _reject_service_account_credentials(self._credentials)
        if not self._credentials.valid:
            if (
                self._credentials.expired or not self._credentials.token
            ) and self._credentials.refresh_token:
                self._credentials.refresh(Request())  # type: ignore[no-untyped-call]
            else:
                raise DriveAuthError(
                    "Google Drive OAuth2 credentials are invalid and cannot be refreshed"
                )
        token = self._credentials.token
        if not token:
            raise DriveAuthError("Google Drive OAuth2 credentials did not yield an access token")
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def _folder_name_variants(folder_name: str) -> list[str]:
        cleaned = folder_name.strip()
        candidates = [cleaned, cleaned.title(), cleaned.lower(), cleaned.upper()]
        return list(dict.fromkeys(c for c in candidates if c))

    def resolve_folder_id(self, folder_name: str, *, parent_id: str | None = None) -> str:
        """Resolve a Drive folder ID by name (case-insensitively, optionally scoped to a parent)."""
        target = folder_name.strip()
        target_lower = target.lower()

        if parent_id is not None:
            escaped_parent = parent_id.replace("'", "\\'")
            query = (
                f"'{escaped_parent}' in parents and "
                f"mimeType = '{FOLDER_MIME_TYPE}' and trashed = false"
            )
            page_size = 100
        else:
            variants = self._folder_name_variants(target)
            name_clauses = [f"name = '{v.replace(chr(39), chr(92) + chr(39))}'" for v in variants]
            name_expr = (
                f"({' or '.join(name_clauses)})" if len(name_clauses) > 1 else name_clauses[0]
            )
            query = f"{name_expr} and mimeType = '{FOLDER_MIME_TYPE}' and trashed = false"
            page_size = 50

        response = self._http.get(
            f"{DRIVE_API_BASE}/files",
            headers=self._auth_headers(),
            params={
                "q": query,
                "fields": "files(id,name)",
                "pageSize": page_size,
            },
        )
        response.raise_for_status()
        files = response.json().get("files", [])

        # Prefer exact case match first, then case-insensitive match
        for item in files:
            if str(item.get("name", "")).strip() == target:
                return str(item["id"])
        for item in files:
            if str(item.get("name", "")).strip().lower() == target_lower:
                return str(item["id"])

        location = f" inside parent '{parent_id}'" if parent_id is not None else ""
        raise FileNotFoundError(f"Google Drive folder '{folder_name}' not found{location}")

    def create_folder(self, folder_name: str, *, parent_id: str | None = None) -> str:
        """Create a Google Drive folder (optionally under `parent_id`) and return its folder ID."""
        cleaned = folder_name.strip()
        if not cleaned:
            raise ValueError("folder_name must not be empty")
        _reject_lock_filename(cleaned)
        body: dict[str, Any] = {
            "name": cleaned,
            "mimeType": FOLDER_MIME_TYPE,
        }
        if parent_id is not None:
            body["parents"] = [parent_id]
        headers = self._auth_headers()
        headers["Content-Type"] = "application/json; charset=UTF-8"
        response = self._http.post(
            f"{DRIVE_API_BASE}/files",
            headers=headers,
            params={"fields": "id,name"},
            json=body,
        )
        response.raise_for_status()
        item = response.json()
        return str(item["id"])

    def resolve_root_folder_id(self) -> str:
        """Resolve and cache the `Audio-swarm` parent folder ID (case-insensitive)."""
        if self._root_folder_id is None:
            self._root_folder_id = self.resolve_folder_id(self._root_folder_name)
        return self._root_folder_id

    def resolve_input_folder_id(self) -> str:
        """Resolve and cache the `Audio-swarm/Input` folder ID without requiring folder-ID env."""
        if self._input_folder_id is None:
            root_id = self.resolve_root_folder_id()
            self._input_folder_id = self.resolve_folder_id("Input", parent_id=root_id)
        return self._input_folder_id

    def resolve_output_folder_id(self) -> str:
        """Resolve and cache the `Audio-swarm/Output` folder ID without requiring folder-ID env."""
        if self._output_folder_id is None:
            root_id = self.resolve_root_folder_id()
            self._output_folder_id = self.resolve_folder_id("Output", parent_id=root_id)
        return self._output_folder_id

    def resolve_references_folder_id(self, *, create_if_missing: bool = True) -> str:
        """Resolve and cache `Audio-swarm/References`, auto-creating it if absent."""
        if self._references_folder_id is None:
            root_id = self.resolve_root_folder_id()
            try:
                self._references_folder_id = self.resolve_folder_id("References", parent_id=root_id)
            except FileNotFoundError:
                if not create_if_missing:
                    raise
                self._references_folder_id = self.create_folder("References", parent_id=root_id)
        return self._references_folder_id

    def resolve_shortlist_folder_id(self, *, create_if_missing: bool = True) -> str:
        """Resolve and cache `Audio-swarm/Shortlist`, auto-creating it if absent."""
        if self._shortlist_folder_id is None:
            root_id = self.resolve_root_folder_id()
            try:
                self._shortlist_folder_id = self.resolve_folder_id("Shortlist", parent_id=root_id)
            except FileNotFoundError:
                if not create_if_missing:
                    raise
                self._shortlist_folder_id = self.create_folder("Shortlist", parent_id=root_id)
        return self._shortlist_folder_id

    def resolve_workspace_folders(self) -> tuple[str, str]:
        """Resolve and return `(input_folder_id, output_folder_id)` under `Audio-swarm`."""
        return self.resolve_input_folder_id(), self.resolve_output_folder_id()

    def get_file_metadata(self, file_id: str) -> DriveFileEntry:
        """Fetch Drive metadata for a single file by its Google Drive `file_id`."""
        cleaned_id = file_id.strip()
        if not cleaned_id:
            raise ValueError("file_id must not be empty")
        response = self._http.get(
            f"{DRIVE_API_BASE}/files/{cleaned_id}",
            headers=self._auth_headers(),
            params={"fields": "id,name,mimeType,size,md5Checksum,modifiedTime,webViewLink"},
        )
        response.raise_for_status()
        item = response.json()
        name = str(item.get("name", cleaned_id))
        _reject_lock_filename(name)
        size_raw = item.get("size")
        return DriveFileEntry(
            file_id=str(item.get("id", cleaned_id)),
            name=name,
            mime_type=str(item.get("mimeType", "application/octet-stream")),
            size_bytes=int(size_raw) if size_raw is not None else None,
            md5_checksum=(
                str(item["md5Checksum"]) if item.get("md5Checksum") is not None else None
            ),
            modified_time=(
                str(item["modifiedTime"]) if item.get("modifiedTime") is not None else None
            ),
            web_view_link=(
                str(item["webViewLink"]) if item.get("webViewLink") is not None else None
            ),
        )

    def list_folder_tracks(self, folder_id: str) -> list[DriveFileEntry]:
        """List non-trashed non-folder files in a Drive folder, ignoring `.lock` entries."""
        escaped_folder = folder_id.replace("'", "\\'")
        query = (
            f"'{escaped_folder}' in parents and trashed = false "
            f"and mimeType != '{FOLDER_MIME_TYPE}'"
        )
        response = self._http.get(
            f"{DRIVE_API_BASE}/files",
            headers=self._auth_headers(),
            params={
                "q": query,
                "fields": "files(id,name,mimeType,size,md5Checksum,modifiedTime)",
                "orderBy": "modifiedTime desc",
                "pageSize": 100,
            },
        )
        response.raise_for_status()

        entries: list[DriveFileEntry] = []
        for item in response.json().get("files", []):
            name = str(item["name"])
            if name.strip().lower().endswith(".lock"):
                continue
            size_raw = item.get("size")
            entries.append(
                DriveFileEntry(
                    file_id=str(item["id"]),
                    name=name,
                    mime_type=str(item.get("mimeType", "application/octet-stream")),
                    size_bytes=int(size_raw) if size_raw is not None else None,
                    md5_checksum=(
                        str(item["md5Checksum"]) if item.get("md5Checksum") is not None else None
                    ),
                    modified_time=(
                        str(item["modifiedTime"]) if item.get("modifiedTime") is not None else None
                    ),
                )
            )
        return entries

    def list_input_tracks(self, *, folder_id: str | None = None) -> list[DriveFileEntry]:
        """List non-trashed non-folder files in `/Input`, ignoring any `.lock` entries."""
        target_folder_id = folder_id or self.resolve_input_folder_id()
        return self.list_folder_tracks(target_folder_id)

    def list_reference_tracks(
        self,
        *,
        folder_id: str | None = None,
        create_if_missing: bool = True,
    ) -> list[DriveFileEntry]:
        """List non-trashed non-folder files in `/References`, ignoring any `.lock` entries."""
        target_folder_id = folder_id or self.resolve_references_folder_id(
            create_if_missing=create_if_missing
        )
        return self.list_folder_tracks(target_folder_id)

    def download_track(
        self,
        file_id: str,
        dest_path: Path,
        *,
        manifest: TrackManifest | Mapping[str, Any] | None = None,
        rights_attestation_confirmed: bool | None = None,
    ) -> tuple[Path, str]:
        """Download a track from Google Drive after enforcing the rights attestation gate.

        Returns `(dest_path, sha256_hex)`.
        """
        _reject_lock_filename(dest_path.name)

        if manifest is not None:
            enforce_rights_attestation(manifest)
        elif rights_attestation_confirmed is not True:
            raise RightsAttestationError(
                "Track download blocked: rights_attestation_confirmed must be True"
            )

        response = self._http.get(
            f"{DRIVE_API_BASE}/files/{file_id}",
            headers=self._auth_headers(),
            params={"alt": "media"},
        )
        response.raise_for_status()

        payload = response.content
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(payload)
        sha256_hex = hashlib.sha256(payload).hexdigest()
        return dest_path, sha256_hex

    def upload_output(
        self,
        local_path: Path,
        *,
        output_folder_id: str | None = None,
        remote_name: str | None = None,
        mime_type: str | None = None,
        manifest: TrackManifest | Mapping[str, Any] | None = None,
    ) -> DriveFileEntry:
        """Upload a finished audio deliverable to Google Drive `/Output`."""
        target_name = remote_name or local_path.name
        _reject_lock_filename(target_name)

        if manifest is not None:
            enforce_rights_attestation(manifest)

        if not local_path.is_file():
            raise FileNotFoundError(f"Output file does not exist: {local_path}")

        target_folder_id = output_folder_id or self.resolve_output_folder_id()

        guessed_mime, _ = mimetypes.guess_type(target_name)
        resolved_mime = mime_type or guessed_mime or "application/octet-stream"

        metadata = {"name": target_name, "parents": [target_folder_id]}
        boundary = f"audio_swarm_{uuid4().hex}"
        file_bytes = local_path.read_bytes()

        body = b"".join(
            [
                f"--{boundary}\r\n".encode("ascii"),
                b"Content-Type: application/json; charset=UTF-8\r\n\r\n",
                json.dumps(metadata).encode("utf-8"),
                f"\r\n--{boundary}\r\n".encode("ascii"),
                f"Content-Type: {resolved_mime}\r\n\r\n".encode("ascii"),
                file_bytes,
                f"\r\n--{boundary}--\r\n".encode("ascii"),
            ]
        )

        headers = self._auth_headers()
        headers["Content-Type"] = f"multipart/related; boundary={boundary}"

        response = self._http.post(
            f"{DRIVE_UPLOAD_BASE}/files",
            headers=headers,
            params={
                "uploadType": "multipart",
                "fields": "id,name,mimeType,size,md5Checksum,modifiedTime,webViewLink",
            },
            content=body,
        )
        response.raise_for_status()
        item = response.json()
        size_raw = item.get("size")
        file_id = str(item["id"])
        web_view_link = (
            str(item["webViewLink"])
            if item.get("webViewLink") is not None
            else f"https://drive.google.com/file/d/{file_id}/view"
        )
        return DriveFileEntry(
            file_id=file_id,
            name=str(item.get("name", target_name)),
            mime_type=str(item.get("mimeType", resolved_mime)),
            size_bytes=int(size_raw) if size_raw is not None else len(file_bytes),
            md5_checksum=(
                str(item["md5Checksum"]) if item.get("md5Checksum") is not None else None
            ),
            modified_time=(
                str(item["modifiedTime"]) if item.get("modifiedTime") is not None else None
            ),
            web_view_link=web_view_link,
        )

    def upload_shortlist(
        self,
        local_path: Path,
        *,
        shortlist_folder_id: str | None = None,
        remote_name: str | None = None,
        mime_type: str | None = None,
        manifest: TrackManifest | Mapping[str, Any] | None = None,
    ) -> DriveFileEntry:
        """Upload a winning autopilot master (AIFF/MP3) to `Audio-swarm/Shortlist`."""
        target_folder_id = shortlist_folder_id or self.resolve_shortlist_folder_id(
            create_if_missing=True
        )
        return self.upload_output(
            local_path,
            output_folder_id=target_folder_id,
            remote_name=remote_name,
            mime_type=mime_type,
            manifest=manifest,
        )
