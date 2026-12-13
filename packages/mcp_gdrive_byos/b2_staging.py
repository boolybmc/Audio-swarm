"""Backblaze B2 S3-compatible staging helper for audio tracks and stems."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import boto3  # type: ignore[import-untyped]


@dataclass(frozen=True)
class B2Config:
    """Configuration for Backblaze B2 S3-compatible object staging."""

    endpoint_url: str
    bucket_name: str
    access_key_id: str
    secret_access_key: str
    region_name: str = "us-west-004"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> B2Config:
        source = env if env is not None else os.environ
        missing = [
            key
            for key in ("B2_ENDPOINT_URL", "B2_BUCKET_NAME", "B2_KEY_ID", "B2_APPLICATION_KEY")
            if not source.get(key)
        ]
        if missing:
            raise ValueError(f"Missing required B2 environment variables: {', '.join(missing)}")

        return cls(
            endpoint_url=source["B2_ENDPOINT_URL"],
            bucket_name=source["B2_BUCKET_NAME"],
            access_key_id=source["B2_KEY_ID"],
            secret_access_key=source["B2_APPLICATION_KEY"],
            region_name=source.get("B2_REGION", "us-west-004"),
        )


class B2StagingClient:
    """Thin typed wrapper over `boto3` S3 client targeting Backblaze B2."""

    def __init__(self, config: B2Config, *, s3_client: Any = None) -> None:
        self._config = config
        self._s3: Any = (
            s3_client
            if s3_client is not None
            else boto3.client(
                "s3",
                endpoint_url=config.endpoint_url,
                aws_access_key_id=config.access_key_id,
                aws_secret_access_key=config.secret_access_key,
                region_name=config.region_name,
            )
        )

    @property
    def bucket_name(self) -> str:
        return self._config.bucket_name

    @staticmethod
    def _validate_key(b2_key: str) -> str:
        cleaned = b2_key.lstrip("/")
        if not cleaned:
            raise ValueError("b2_key must be non-empty")
        if cleaned.lower().endswith(".lock"):
            raise ValueError(f"Staging '.lock' keys are forbidden ('{cleaned}')")
        return cleaned

    def upload_file(
        self,
        local_path: Path,
        b2_key: str,
        *,
        content_type: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> str:
        """Upload a local audio file or stem to Backblaze B2."""
        key = self._validate_key(b2_key)
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")

        extra_args: dict[str, Any] = {}
        if content_type is not None:
            extra_args["ContentType"] = content_type
        if metadata:
            extra_args["Metadata"] = dict(metadata)

        if extra_args:
            self._s3.upload_file(
                str(local_path), self._config.bucket_name, key, ExtraArgs=extra_args
            )
        else:
            self._s3.upload_file(str(local_path), self._config.bucket_name, key)
        return key

    def download_file(self, b2_key: str, dest_path: Path) -> Path:
        """Download an object from Backblaze B2 to a local destination path."""
        key = self._validate_key(b2_key)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self._config.bucket_name, key, str(dest_path))
        return dest_path

    def upload_stems(
        self,
        stem_paths: Mapping[str, Path],
        track_id: UUID | str,
    ) -> dict[str, str]:
        """Upload separated stem files under `stems/{track_id}/{stem_name}{ext}`."""
        keys: dict[str, str] = {}
        for stem_name, local_path in stem_paths.items():
            suffix = local_path.suffix or ".wav"
            b2_key = f"stems/{track_id}/{stem_name}{suffix}"
            keys[stem_name] = self.upload_file(local_path, b2_key, content_type="audio/wav")
        return keys

    def download_stems(
        self,
        stem_b2_keys: Mapping[str, str],
        dest_dir: Path,
    ) -> dict[str, Path]:
        """Download stem objects into `dest_dir` and return local path mapping."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        downloaded: dict[str, Path] = {}
        for stem_name, b2_key in stem_b2_keys.items():
            suffix = Path(b2_key).suffix or ".wav"
            local_path = dest_dir / f"{stem_name}{suffix}"
            downloaded[stem_name] = self.download_file(b2_key, local_path)
        return downloaded

    def list_keys(self, prefix: str = "") -> list[str]:
        """List staged object keys matching a prefix."""
        response: dict[str, Any] = self._s3.list_objects_v2(
            Bucket=self._config.bucket_name,
            Prefix=prefix,
        )
        return [str(obj["Key"]) for obj in response.get("Contents", [])]

    def delete_object(self, b2_key: str) -> None:
        """Delete a staged object from Backblaze B2."""
        key = self._validate_key(b2_key)
        self._s3.delete_object(Bucket=self._config.bucket_name, Key=key)
