"""Backblaze B2 S3-compatible staging helper for audio tracks and stems."""

from __future__ import annotations

import contextlib
import importlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import boto3  # type: ignore[import-untyped]

DEFAULT_MODAL_STAGING_VOLUME = "audio-swarm-staging"

_B2_ENDPOINT_REGION_RE = re.compile(r"s3\.([a-z0-9-]+)\.backblazeb2\.com", re.IGNORECASE)
_B2_SAFE_SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
_B2_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_B2_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_b2_key_segment(name: str, *, fallback: str = "audio") -> str:
    """Return a URL-safe ASCII S3/B2 key segment (`[A-Za-z0-9._-]+`).

    Clean ASCII names like ``ukg_demo.wav`` or ``test_track.mp3`` are preserved
    verbatim while spaces, parentheses, ampersands, and brackets in DJ filenames
    are safely collapsed to underscores so Backblaze B2 SigV4 ``HeadObject`` /
    ``GetObject`` requests never hit canonical URI encoding mismatches.
    """
    raw = (name or "").strip()
    if not raw:
        return fallback
    p = Path(raw)
    raw_suffix = p.suffix
    if raw_suffix and _B2_SAFE_SUFFIX_RE.match(raw_suffix):
        raw_stem = p.stem
        suffix = raw_suffix
    else:
        raw_stem = raw
        suffix = ""

    cleaned_stem = _B2_UNSAFE_CHARS_RE.sub("_", raw_stem)
    cleaned_stem = _B2_MULTI_UNDERSCORE_RE.sub("_", cleaned_stem).strip("_.")
    if not cleaned_stem:
        fb = Path(fallback)
        fb_stem = _B2_MULTI_UNDERSCORE_RE.sub("_", _B2_UNSAFE_CHARS_RE.sub("_", fb.stem)).strip(
            "_."
        )
        cleaned_stem = fb_stem or "audio"
        if not suffix and fb.suffix and _B2_SAFE_SUFFIX_RE.match(fb.suffix):
            suffix = fb.suffix
    return f"{cleaned_stem}{suffix}"


def _infer_b2_region(endpoint_url: str) -> str | None:
    match = _B2_ENDPOINT_REGION_RE.search(endpoint_url)
    return match.group(1) if match else None


def _normalize_b2_endpoint(endpoint_url: str) -> str:
    cleaned = endpoint_url.strip()
    if cleaned and not cleaned.startswith(("http://", "https://")):
        return f"https://{cleaned}"
    return cleaned


@dataclass(frozen=True)
class B2Config:
    """Configuration for Modal Volume v2, Cloudflare R2, or Backblaze B2 object staging."""

    endpoint_url: str
    bucket_name: str
    access_key_id: str
    secret_access_key: str = field(repr=False)
    region_name: str = "us-west-004"
    provider: str = "backblaze_b2"

    @classmethod
    def modal_volume(cls, volume_name: str = DEFAULT_MODAL_STAGING_VOLUME) -> B2Config:
        """Build a zero-egress Modal Volume v2 staging configuration."""
        cleaned = (volume_name or DEFAULT_MODAL_STAGING_VOLUME).strip() or (
            DEFAULT_MODAL_STAGING_VOLUME
        )
        return cls(
            endpoint_url=f"modal://{cleaned}",
            bucket_name=cleaned,
            access_key_id="modal_volume",
            secret_access_key="",
            region_name="modal",
            provider="modal_volume",
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> B2Config:
        source = env if env is not None else os.environ

        # Priority 1: Zero-egress Cloudflare R2 drop-in override when all 4 R2 vars are set
        r2_endpoint = (source.get("R2_ENDPOINT_URL") or "").strip()
        r2_bucket = (source.get("R2_BUCKET_NAME") or "").strip()
        r2_key_id = (source.get("R2_ACCESS_KEY_ID") or "").strip()
        r2_secret = (source.get("R2_SECRET_ACCESS_KEY") or "").strip()
        if r2_endpoint and r2_bucket and r2_key_id and r2_secret:
            r2_region = (source.get("R2_REGION") or "").strip() or "auto"
            return cls(
                endpoint_url=_normalize_b2_endpoint(r2_endpoint),
                bucket_name=r2_bucket,
                access_key_id=r2_key_id,
                secret_access_key=r2_secret,
                region_name=r2_region,
                provider="cloudflare_r2",
            )

        modal_ready = bool((source.get("MODAL_TOKEN_ID") or "").strip()) and bool(
            (source.get("MODAL_TOKEN_SECRET") or "").strip()
        )
        requested_provider = (source.get("AUDIO_SWARM_STAGING_PROVIDER") or "").strip().lower()
        modal_vol_name = (
            source.get("MODAL_STAGING_VOLUME_NAME") or DEFAULT_MODAL_STAGING_VOLUME
        ).strip() or DEFAULT_MODAL_STAGING_VOLUME

        # Priority 2: Explicit Modal Volume v2 staging selection when Modal credentials exist
        if requested_provider == "modal_volume" and modal_ready:
            return cls.modal_volume(modal_vol_name)

        # Priority 3: Backblaze B2 when all 4 B2 vars are configured
        endpoint_raw = (source.get("B2_ENDPOINT_URL") or "").strip()
        bucket_name = (source.get("B2_BUCKET_NAME") or "").strip()
        access_key_id = (source.get("B2_KEY_ID") or source.get("B2_ACCESS_KEY_ID") or "").strip()
        secret_access_key = (
            source.get("B2_APP_KEY") or source.get("B2_APPLICATION_KEY") or ""
        ).strip()

        missing: list[str] = []
        if not endpoint_raw:
            missing.append("B2_ENDPOINT_URL")
        if not bucket_name:
            missing.append("B2_BUCKET_NAME")
        if not access_key_id:
            missing.append("B2_KEY_ID")
        if not secret_access_key:
            missing.append("B2_APP_KEY")
        if missing:
            # Priority 4: Fall back to zero-egress Modal Volume v2 when Modal credentials exist
            if modal_ready:
                return cls.modal_volume(modal_vol_name)
            raise ValueError(f"Missing required B2 environment variables: {', '.join(missing)}")

        endpoint_url = _normalize_b2_endpoint(endpoint_raw)
        region_name = (
            (source.get("B2_REGION") or "").strip()
            or _infer_b2_region(endpoint_url)
            or "us-west-004"
        )
        return cls(
            endpoint_url=endpoint_url,
            bucket_name=bucket_name,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            region_name=region_name,
            provider="backblaze_b2",
        )


class B2StagingClient:
    """Typed staging wrapper over Modal Volume v2, Cloudflare R2, or Backblaze B2."""

    def __init__(
        self,
        config: B2Config,
        *,
        s3_client: Any = None,
        modal_volume: Any = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._config = config
        self._modal_volume: Any = modal_volume
        self._env: dict[str, str] | None = dict(env) if env is not None else None
        if s3_client is not None:
            self._s3: Any = s3_client
        elif config.provider == "modal_volume":
            self._s3 = None
        else:
            botocore_cfg_cls: Any = importlib.import_module("botocore.config").Config
            client_cfg = botocore_cfg_cls(
                connect_timeout=15,
                read_timeout=60,
                retries={"max_attempts": 2, "mode": "standard"},
            )
            self._s3 = boto3.client(
                "s3",
                endpoint_url=config.endpoint_url,
                aws_access_key_id=config.access_key_id,
                aws_secret_access_key=config.secret_access_key,
                region_name=config.region_name,
                config=client_cfg,
            )

    @property
    def config(self) -> B2Config:
        return self._config

    @property
    def bucket_name(self) -> str:
        return self._config.bucket_name

    @property
    def provider(self) -> str:
        return self._config.provider

    def _use_modal_volume(self) -> bool:
        return self._config.provider == "modal_volume" and self._s3 is None

    def _get_modal_volume(self) -> Any:
        if self._modal_volume is not None:
            return self._modal_volume
        if self._env:
            for env_key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
                val = (self._env.get(env_key) or "").strip()
                if val:
                    os.environ.setdefault(env_key, val)
        modal_mod: Any = importlib.import_module("modal")
        self._modal_volume = modal_mod.Volume.from_name(
            self._config.bucket_name,
            create_if_missing=True,
            version=2,
        )
        return self._modal_volume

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
        """Upload a local audio file or stem to the configured staging backend."""
        key = self._validate_key(b2_key)
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")

        if self._use_modal_volume():
            vol = self._get_modal_volume()
            with vol.batch_upload(force=True) as batch:
                batch.put_file(str(local_path), f"/{key}")
            return key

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

    @staticmethod
    def _is_head_object_forbidden(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        if isinstance(response, Mapping):
            err = response.get("Error")
            if isinstance(err, Mapping):
                code = str(err.get("Code") or "").strip()
                if code in {"403", "Forbidden", "AccessDenied"}:
                    return True
        msg = str(exc)
        return "HeadObject" in msg or "403" in msg or "Forbidden" in msg

    def download_file(self, b2_key: str, dest_path: Path) -> Path:
        """Download an object from the configured staging backend to a local path."""
        key = self._validate_key(b2_key)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if self._use_modal_volume():
            vol = self._get_modal_volume()
            with dest_path.open("wb") as fh:
                vol.read_file_into_fileobj(f"/{key}", fh)
            return dest_path

        try:
            self._s3.download_file(self._config.bucket_name, key, str(dest_path))
        except Exception as exc:
            if not (hasattr(self._s3, "get_object") and self._is_head_object_forbidden(exc)):
                raise
            response = self._s3.get_object(Bucket=self._config.bucket_name, Key=key)
            body = response["Body"]
            try:
                with dest_path.open("wb") as fh:
                    while True:
                        chunk = body.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
            finally:
                close_fn = getattr(body, "close", None)
                if callable(close_fn):
                    close_fn()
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
        if self._use_modal_volume():
            vol = self._get_modal_volume()
            remote_prefix = f"/{prefix.lstrip('/')}" if prefix else "/"
            try:
                entries = vol.listdir(remote_prefix, recursive=True)
            except FileNotFoundError:
                return []
            return [
                str(getattr(entry, "path", "")).lstrip("/")
                for entry in entries
                if getattr(entry, "path", "") and getattr(entry, "type", 1) != 2
            ]

        response: dict[str, Any] = self._s3.list_objects_v2(
            Bucket=self._config.bucket_name,
            Prefix=prefix,
        )
        return [str(obj["Key"]) for obj in response.get("Contents", [])]

    def delete_object(self, b2_key: str) -> None:
        """Delete a staged object from the configured staging backend."""
        key = self._validate_key(b2_key)
        if self._use_modal_volume():
            vol = self._get_modal_volume()
            with contextlib.suppress(FileNotFoundError):
                vol.remove_file(f"/{key}", recursive=False)
            return
        self._s3.delete_object(Bucket=self._config.bucket_name, Key=key)

    def cleanup_prefix(self, prefix: str) -> None:
        """Recursively remove a job prefix on Modal Volume v2 (no-op for S3 providers)."""
        if not self._use_modal_volume():
            return
        cleaned = (prefix or "").strip("/")
        if not cleaned:
            return
        with contextlib.suppress(Exception):
            self._get_modal_volume().remove_file(f"/{cleaned}", recursive=True)
