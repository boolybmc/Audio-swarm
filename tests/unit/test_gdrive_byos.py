"""Deterministic offline unit tests for `packages/mcp_gdrive_byos`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from google.oauth2.credentials import Credentials

from packages.contracts import TrackManifest
from packages.mcp_gdrive_byos import (
    B2Config,
    B2StagingClient,
    DriveAuthError,
    DriveLockFileForbiddenError,
    GDriveBYOSMCPServer,
    GoogleDriveBYOSClient,
    RightsAttestationError,
    ScratchWorkspace,
    enforce_rights_attestation,
    load_oauth_credentials,
    scratch_workspace,
)


class _FakeS3Client:
    """In-memory mock of a boto3 S3 client for Backblaze B2 staging tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.extra_args: dict[tuple[str, str], dict[str, Any]] = {}

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, Any] | None = None,
    ) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()
        if ExtraArgs is not None:
            self.extra_args[(bucket, key)] = dict(ExtraArgs)

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        if (bucket, key) not in self.objects:
            raise KeyError(f"Missing S3 object: {bucket}/{key}")
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def list_objects_v2(self, Bucket: str, Prefix: str = "") -> dict[str, Any]:
        contents = [
            {"Key": key}
            for (bucket, key) in sorted(self.objects)
            if bucket == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": contents}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


def _make_oauth_credentials(*, valid: bool = True, expired: bool = False) -> MagicMock:
    creds = MagicMock(spec=Credentials)
    creds.valid = valid
    creds.expired = expired
    creds.refresh_token = "refresh-token-123"
    creds.token = "access-token-abc"
    return creds


def test_reject_service_account_json_and_credentials() -> None:
    sa_json = json.dumps(
        {
            "type": "service_account",
            "project_id": "demo",
            "private_key": "-----BEGIN PRIVATE KEY-----",
            "client_email": "bot@demo.iam.gserviceaccount.com",
        }
    )
    with pytest.raises(DriveAuthError, match="Service Account"):
        load_oauth_credentials(token_json=sa_json)

    class _FakeServiceAccountCreds:
        service_account_email = "bot@demo.iam.gserviceaccount.com"
        valid = True
        token = "nope"

    with pytest.raises(DriveAuthError, match="Service Account"):
        GoogleDriveBYOSClient(_FakeServiceAccountCreds())  # type: ignore[arg-type]


def test_rights_attestation_gate_blocks_unconfirmed_download(tmp_path: Path) -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, content=b"audio-bytes")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = GoogleDriveBYOSClient(
        _make_oauth_credentials(),
        input_folder_id="in-folder",
        output_folder_id="out-folder",
        http_client=http_client,
    )

    with pytest.raises(RightsAttestationError):
        client.download_track(
            "file-123",
            tmp_path / "track.wav",
            rights_attestation_confirmed=False,
        )
    assert called is False

    with pytest.raises(RightsAttestationError):
        enforce_rights_attestation({"rights_attestation_confirmed": False})


def test_drive_lock_files_are_skipped_and_forbidden(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer access-token-abc"
        return httpx.Response(
            200,
            json={
                "files": [
                    {
                        "id": "file-1",
                        "name": "ukg_dub.wav",
                        "mimeType": "audio/wav",
                        "size": "1024",
                    },
                    {
                        "id": "file-lock",
                        "name": "ukg_dub.wav.lock",
                        "mimeType": "text/plain",
                        "size": "12",
                    },
                ]
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = GoogleDriveBYOSClient(
        _make_oauth_credentials(),
        input_folder_id="in-folder",
        output_folder_id="out-folder",
        http_client=http_client,
    )

    entries = client.list_input_tracks()
    assert len(entries) == 1
    assert entries[0].file_id == "file-1"
    assert entries[0].name == "ukg_dub.wav"

    with pytest.raises(DriveLockFileForbiddenError):
        client.download_track(
            "file-lock",
            tmp_path / "job.lock",
            rights_attestation_confirmed=True,
        )

    dummy_file = tmp_path / "track.wav"
    dummy_file.write_bytes(b"RIFF")
    with pytest.raises(DriveLockFileForbiddenError):
        client.upload_output(dummy_file, remote_name="track.wav.lock")


def test_oauth_refresh_and_full_ingest_stage_publish_flow(tmp_path: Path) -> None:
    audio_payload = b"RIFF-MOCK-WAV-DATA-48KHZ"
    expected_sha = hashlib.sha256(audio_payload).hexdigest()
    uploaded_multipart: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files/drive-file-99"):
            return httpx.Response(200, content=audio_payload)
        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            uploaded_multipart.append(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "out-file-77",
                    "name": "final_ukg_master.aiff",
                    "mimeType": "audio/aiff",
                    "size": str(len(audio_payload)),
                },
            )
        return httpx.Response(404)

    creds = _make_oauth_credentials(valid=False, expired=True)

    def _refresh(_req: Any) -> None:
        creds.valid = True
        creds.expired = False
        creds.token = "refreshed-token-xyz"

    creds.refresh.side_effect = _refresh

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    drive_client = GoogleDriveBYOSClient(
        creds,
        input_folder_id="in-folder",
        output_folder_id="out-folder",
        http_client=http_client,
    )

    fake_s3 = _FakeS3Client()
    b2_config = B2Config.from_env(
        {
            "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
            "B2_BUCKET_NAME": "audio-swarm-staging",
            "B2_KEY_ID": "key-id",
            "B2_APPLICATION_KEY": "app-key",
        }
    )
    b2_client = B2StagingClient(b2_config, s3_client=fake_s3)

    scratch_root = tmp_path / "scratch_parent"
    server = GDriveBYOSMCPServer(drive_client, b2_client, scratch_base_dir=scratch_root)

    track_id = uuid4()
    manifest = server.ingest_track_to_b2(
        source_drive_file_id="drive-file-99",
        original_filename="ukg_demo.wav",
        target_genre="uk_garage",
        duration_sec=185.0,
        rights_attestation_confirmed=True,
        track_id=track_id,
    )

    assert isinstance(manifest, TrackManifest)
    assert manifest.source_sha256 == expected_sha
    assert manifest.staging_b2_key == f"staging/{track_id}/ukg_demo.wav"
    assert creds.refresh.call_count == 1
    assert fake_s3.objects[(b2_config.bucket_name, manifest.staging_b2_key)] == audio_payload
    # Scratch directory must have been cleaned up after ingestion
    assert list(scratch_root.iterdir()) == []

    # Stage stems and download them back
    stem_dir = tmp_path / "stems_src"
    stem_dir.mkdir()
    drums_file = stem_dir / "drums.wav"
    bass_file = stem_dir / "bass.wav"
    drums_file.write_bytes(b"DRUMS")
    bass_file.write_bytes(b"BASS")

    stem_keys = server.stage_stems_to_b2(track_id, {"drums": drums_file, "bass": bass_file})
    assert stem_keys == {
        "drums": f"stems/{track_id}/drums.wav",
        "bass": f"stems/{track_id}/bass.wav",
    }
    restored = b2_client.download_stems(stem_keys, tmp_path / "stems_dst")
    assert restored["drums"].read_bytes() == b"DRUMS"
    assert restored["bass"].read_bytes() == b"BASS"

    # Publish finished output to Drive /Output
    master_file = tmp_path / "final_ukg_master.aiff"
    master_file.write_bytes(audio_payload)
    published = server.publish_output_to_drive(manifest, master_file)
    assert published["file_id"] == "out-file-77"
    assert published["name"] == "final_ukg_master.aiff"
    assert len(uploaded_multipart) == 1
    assert b"out-folder" in uploaded_multipart[0]


def test_mcp_server_blocks_unconfirmed_rights_before_download(tmp_path: Path) -> None:
    drive_client = MagicMock(spec=GoogleDriveBYOSClient)
    b2_client = MagicMock(spec=B2StagingClient)
    server = GDriveBYOSMCPServer(drive_client, b2_client, scratch_base_dir=tmp_path)

    with pytest.raises(RightsAttestationError):
        server.ingest_track_to_b2(
            source_drive_file_id="drive-1",
            original_filename="unlicensed.wav",
            target_genre="bassline",
            duration_sec=120.0,
            rights_attestation_confirmed=False,
        )

    drive_client.download_track.assert_not_called()
    b2_client.upload_file.assert_not_called()


def test_scratch_workspace_cleans_up_on_exception_and_blocks_traversal(tmp_path: Path) -> None:
    created_dir: Path | None = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        ScratchWorkspace("job-err", base_dir=tmp_path) as ws,
    ):
        created_dir = ws.root
        temp_audio = ws.path("input", "temp.wav")
        temp_audio.write_bytes(b"temporary")
        assert temp_audio.exists()
        with pytest.raises(ValueError, match="escapes"):
            ws.path("..", "escape.wav")
        raise RuntimeError("boom")

    assert created_dir is not None
    assert not created_dir.exists()

    # Also verify functional helper cleans up on exception
    helper_dir: Path | None = None
    with pytest.raises(KeyError), scratch_workspace("job-helper", base_dir=tmp_path) as ws2:
        helper_dir = ws2.root
        (ws2.stems_dir / "bass.wav").write_bytes(b"123")
        raise KeyError("fail")
    assert helper_dir is not None
    assert not helper_dir.exists()


@pytest.mark.asyncio
async def test_scratch_workspace_async_cleanup_on_exception(tmp_path: Path) -> None:
    created_dir: Path | None = None
    with pytest.raises(ValueError, match="async boom"):
        async with ScratchWorkspace("job-async", base_dir=tmp_path) as ws:
            created_dir = ws.root
            (ws.output_dir / "render.wav").write_bytes(b"data")
            assert created_dir.exists()
            raise ValueError("async boom")

    assert created_dir is not None
    assert not created_dir.exists()


def test_auto_resolves_audio_swarm_parent_and_input_output_folders_without_folder_ids(
    tmp_path: Path,
) -> None:
    seen_queries: list[str] = []
    uploaded_payloads: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            seen_queries.append(q)
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                # Simulate Drive returning mixed-case 'Audio-Swarm' folder
                return httpx.Response(
                    200,
                    json={"files": [{"id": "root-audio-swarm-id", "name": "Audio-Swarm"}]},
                )
            if "'root-audio-swarm-id' in parents" in q and "folder" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "child-input-id", "name": "Input"},
                            {"id": "child-output-id", "name": "Output"},
                        ]
                    },
                )
            if "'child-input-id' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "track-mp3-1",
                                "name": "test_track.mp3",
                                "mimeType": "audio/mpeg",
                                "size": "2048",
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"files": []})

        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            uploaded_payloads.append(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "uploaded-out-42",
                    "name": "test_track_uk_garage_master.aiff",
                    "mimeType": "audio/aiff",
                    "size": "16",
                    "webViewLink": "https://drive.google.com/file/d/uploaded-out-42/view",
                },
            )
        return httpx.Response(404)

    # Construct client with NO folder-ID env vars or constructor args
    client = GoogleDriveBYOSClient.from_env(
        {
            "GDRIVE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GDRIVE_CLIENT_SECRET": "csecret",
            "GDRIVE_REFRESH_TOKEN": "1//refresh",
        },
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    # Stub OAuth credentials as valid for offline MockTransport execution
    client._credentials = _make_oauth_credentials(valid=True)

    tracks = client.list_input_tracks()
    assert len(tracks) == 1
    assert tracks[0].file_id == "track-mp3-1"
    assert tracks[0].name == "test_track.mp3"

    master_aiff = tmp_path / "test_track_uk_garage_master.aiff"
    master_aiff.write_bytes(b"FORM-MOCK-AIFF!!")
    uploaded = client.upload_output(master_aiff)

    assert uploaded.file_id == "uploaded-out-42"
    assert uploaded.name == "test_track_uk_garage_master.aiff"
    assert uploaded.web_view_link == "https://drive.google.com/file/d/uploaded-out-42/view"
    assert len(uploaded_payloads) == 1
    assert b"child-output-id" in uploaded_payloads[0]

    # Root folder query should have been cached (queried once across both Input and Output)
    root_queries = [q for q in seen_queries if "Audio-swarm" in q or "Audio-Swarm" in q]
    assert len(root_queries) == 1
    assert any("'root-audio-swarm-id' in parents" in q for q in seen_queries)
