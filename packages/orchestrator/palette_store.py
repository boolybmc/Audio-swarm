"""Saved Sound Palettes store backed by Neon Postgres (optional) + static Studio JSON mirror.

Stores named Sound Cluster palettes (`palette_id`, `name`, `target_genre`, `references`,
`cluster_dna`, `updated_utc`) so producers can save a Mimic Palette once and reload its
references, weights, and acoustic DNA in one click from `docs/index.html`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from packages.hive_mind.store import build_neon_conninfo, resolve_neon_dsn

DEFAULT_PALETTES_JSON_PATH = Path("docs/sound_palettes.json")
MAX_SAVED_PALETTES = 50

_SLUG_RE = re.compile(r"[^a-z0-9]+")

CREATE_SOUND_PALETTES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sound_palettes (
    palette_id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    target_genre TEXT NOT NULL,
    references_json JSONB NOT NULL,
    cluster_dna JSONB NOT NULL,
    spectral_vector DOUBLE PRECISION[] NOT NULL DEFAULT ARRAY[0.3333, 0.3333, 0.3334],
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _slugify_palette_name(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    if not slug:
        return f"palette-{uuid4().hex[:8]}"
    return slug[:48]


def _normalize_palette_references(
    references: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for ref in list(references)[:5]:
        filename = str(ref.get("filename") or "").strip()
        if not filename:
            continue
        drive_id_raw = ref.get("drive_file_id")
        drive_id = str(drive_id_raw).strip() if drive_id_raw else None
        weight = max(0.0, float(ref.get("weight", 1.0)))
        cleaned.append(
            {
                "filename": filename,
                "drive_file_id": drive_id,
                "weight": round(weight, 4),
            }
        )
    total = sum(float(r["weight"]) for r in cleaned)
    if cleaned and total > 0.0:
        running = 0.0
        for idx, entry in enumerate(cleaned):
            if idx == len(cleaned) - 1:
                entry["weight"] = round(max(0.0, 1.0 - running), 4)
            else:
                w = round(float(entry["weight"]) / total, 4)
                entry["weight"] = w
                running += w
    return cleaned


def _normalize_spectral_profile(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        vals = [max(0.0, float(x)) for x in raw]
        total = sum(vals)
        if total > 0.0:
            return [round(v / total, 4) for v in vals]
    return [0.3333, 0.3333, 0.3334]


@dataclass(frozen=True)
class SavedSoundPalette:
    """Persisted named Sound Cluster palette (secret-free)."""

    palette_id: str
    name: str
    target_genre: str
    references: list[dict[str, Any]]
    cluster_dna: dict[str, Any]
    updated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "palette_id": self.palette_id,
            "name": self.name,
            "target_genre": self.target_genre,
            "references": list(self.references),
            "cluster_dna": dict(self.cluster_dna),
            "updated_utc": self.updated_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SavedSoundPalette:
        updated_utc = str(
            data.get("updated_utc")
            or (data.get("cluster_dna") or {}).get("updated_utc")
            or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        raw_dna = dict(data.get("cluster_dna") or {})
        raw_dna.setdefault("updated_utc", updated_utc)
        raw_dna["spectral_band_profile"] = _normalize_spectral_profile(
            raw_dna.get("spectral_band_profile")
        )
        return cls(
            palette_id=str(data.get("palette_id") or _slugify_palette_name(str(data.get("name")))),
            name=str(data.get("name") or "Untitled Palette").strip(),
            target_genre=str(data.get("target_genre") or "uk_garage").strip(),
            references=_normalize_palette_references(data.get("references") or []),
            cluster_dna=raw_dna,
            updated_utc=updated_utc,
        )


class SoundPaletteStore:
    """Manages Saved Sound Palettes across optional Neon Postgres + `docs/sound_palettes.json`."""

    def __init__(
        self,
        *,
        json_path: Path = DEFAULT_PALETTES_JSON_PATH,
        dsn: str | None = None,
        env: Mapping[str, str] | None = None,
        max_palettes: int = MAX_SAVED_PALETTES,
    ) -> None:
        self.json_path = json_path
        self.max_palettes = max(1, int(max_palettes))
        if dsn is not None:
            self._dsn: str | None = dsn.strip() or None
        else:
            source_env = env if env is not None else os.environ
            try:
                self._dsn = resolve_neon_dsn(source_env)
            except ValueError:
                self._dsn = None

    @property
    def neon_enabled(self) -> bool:
        return bool(self._dsn)

    def _read_json_palettes(self) -> list[SavedSoundPalette]:
        if not self.json_path.is_file():
            return []
        try:
            parsed = json.loads(self.json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

        raw_list: list[Any]
        if isinstance(parsed, dict) and isinstance(parsed.get("palettes"), list):
            raw_list = parsed["palettes"]
        elif isinstance(parsed, list):
            raw_list = parsed
        else:
            return []

        palettes: list[SavedSoundPalette] = []
        for entry in raw_list:
            if isinstance(entry, Mapping):
                palettes.append(SavedSoundPalette.from_dict(entry))
        palettes.sort(key=lambda p: p.updated_utc, reverse=True)
        return palettes[: self.max_palettes]

    def _write_json_palettes(self, palettes: Sequence[SavedSoundPalette]) -> Path:
        ordered = sorted(palettes, key=lambda p: p.updated_utc, reverse=True)[: self.max_palettes]
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        doc = {
            "schema_version": "1.0",
            "max_palettes": self.max_palettes,
            "updated_utc": ordered[0].updated_utc if ordered else now_utc,
            "palettes": [p.to_dict() for p in ordered],
        }
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return self.json_path

    def _run_neon_op(self, fn: Any) -> Any:
        """Execute a short-lived Neon Postgres operation fail-soft without leaking secrets."""
        if not self._dsn:
            return None
        try:
            import psycopg

            conninfo = build_neon_conninfo(self._dsn)
            with psycopg.connect(conninfo, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(CREATE_SOUND_PALETTES_TABLE_SQL)
                return fn(cur)
        except Exception:
            return None

    def list_palettes(self) -> list[SavedSoundPalette]:
        """List saved palettes newest-first (capped at `max_palettes`), merging Neon fail-soft."""
        by_id: dict[str, SavedSoundPalette] = {p.palette_id: p for p in self._read_json_palettes()}

        if self._dsn:

            def _fetch(cur: Any) -> list[SavedSoundPalette]:
                cur.execute(
                    """
                    SELECT palette_id, name, target_genre, references_json, cluster_dna, updated_utc
                    FROM sound_palettes
                    ORDER BY updated_utc DESC
                    LIMIT %s
                    """,
                    (self.max_palettes,),
                )
                rows = cur.fetchall() or []
                loaded: list[SavedSoundPalette] = []
                for row in rows:
                    pid, name, genre, refs_json, dna_json, updated = row
                    ts = (
                        updated.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if hasattr(updated, "astimezone")
                        else str(updated)
                    )
                    loaded.append(
                        SavedSoundPalette.from_dict(
                            {
                                "palette_id": str(pid),
                                "name": str(name),
                                "target_genre": str(genre),
                                "references": refs_json if isinstance(refs_json, list) else [],
                                "cluster_dna": dna_json if isinstance(dna_json, dict) else {},
                                "updated_utc": ts,
                            }
                        )
                    )
                return loaded

            neon_palettes = self._run_neon_op(_fetch)
            if isinstance(neon_palettes, list):
                for pal in neon_palettes:
                    existing = by_id.get(pal.palette_id)
                    if existing is None or pal.updated_utc >= existing.updated_utc:
                        by_id[pal.palette_id] = pal

        ordered = sorted(by_id.values(), key=lambda p: p.updated_utc, reverse=True)
        return ordered[: self.max_palettes]

    def get_palette(self, palette_id: str) -> SavedSoundPalette | None:
        """Load a single saved Sound Palette by `palette_id`."""
        wanted = palette_id.strip()
        if not wanted:
            return None
        for pal in self._read_json_palettes():
            if pal.palette_id == wanted:
                return pal
        if self._dsn:

            def _fetch_one(cur: Any) -> SavedSoundPalette | None:
                cur.execute(
                    """
                    SELECT palette_id, name, target_genre, references_json, cluster_dna, updated_utc
                    FROM sound_palettes
                    WHERE palette_id = %s
                    LIMIT 1
                    """,
                    (wanted,),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                pid, name, genre, refs_json, dna_json, updated = row
                ts = (
                    updated.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if hasattr(updated, "astimezone")
                    else str(updated)
                )
                return SavedSoundPalette.from_dict(
                    {
                        "palette_id": str(pid),
                        "name": str(name),
                        "target_genre": str(genre),
                        "references": refs_json if isinstance(refs_json, list) else [],
                        "cluster_dna": dna_json if isinstance(dna_json, dict) else {},
                        "updated_utc": ts,
                    }
                )

            found = self._run_neon_op(_fetch_one)
            if isinstance(found, SavedSoundPalette):
                return found
        return None

    def upsert_palette(
        self,
        *,
        name: str,
        target_genre: str,
        references: Sequence[Mapping[str, Any]],
        cluster_dna: Mapping[str, Any],
        blueprint: str = "",
        palette_id: str | None = None,
        updated_utc: str | None = None,
    ) -> SavedSoundPalette:
        """Create or update a named Sound Palette (deduplicated by case-insensitive `name`)."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Sound Palette name must be non-empty")

        norm_refs = _normalize_palette_references(references)
        if not norm_refs:
            raise ValueError("Sound Palette must include at least one reference track")

        ts = updated_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing_list = self._read_json_palettes()

        # Deduplicate / update by case-insensitive name (or explicit palette_id)
        resolved_id = (palette_id or "").strip()
        kept: list[SavedSoundPalette] = []
        for item in existing_list:
            if item.name.strip().lower() == cleaned_name.lower() or (
                resolved_id and item.palette_id == resolved_id
            ):
                if not resolved_id:
                    resolved_id = item.palette_id
            else:
                kept.append(item)

        if not resolved_id:
            resolved_id = _slugify_palette_name(cleaned_name)
            existing_ids = {p.palette_id for p in kept}
            if resolved_id in existing_ids:
                resolved_id = f"{resolved_id}-{uuid4().hex[:6]}"

        spectral = _normalize_spectral_profile(cluster_dna.get("spectral_band_profile"))
        dna_payload: dict[str, Any] = {
            "target_bpm": cluster_dna.get("target_bpm"),
            "target_key_camelot": cluster_dna.get("target_key_camelot"),
            "target_key_musical": cluster_dna.get("target_key_musical"),
            "target_swing_ratio": cluster_dna.get("target_swing_ratio"),
            "target_lufs": cluster_dna.get("target_lufs"),
            "spectral_band_profile": spectral,
            "blueprint": blueprint.strip() or str(cluster_dna.get("blueprint") or "").strip(),
            "updated_utc": ts,
        }

        saved = SavedSoundPalette(
            palette_id=resolved_id,
            name=cleaned_name,
            target_genre=target_genre.strip() or "uk_garage",
            references=norm_refs,
            cluster_dna=dna_payload,
            updated_utc=ts,
        )

        # Upsert into Neon Postgres when configured (fail-soft if Neon is temporarily unreachable)
        if self._dsn:

            def _upsert(cur: Any) -> None:
                from psycopg.types.json import Jsonb

                cur.execute(
                    """
                    INSERT INTO sound_palettes (
                        palette_id, name, target_genre, references_json,
                        cluster_dna, spectral_vector, updated_utc
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (name) DO UPDATE SET
                        target_genre = EXCLUDED.target_genre,
                        references_json = EXCLUDED.references_json,
                        cluster_dna = EXCLUDED.cluster_dna,
                        spectral_vector = EXCLUDED.spectral_vector,
                        updated_utc = EXCLUDED.updated_utc
                    """,
                    (
                        saved.palette_id,
                        saved.name,
                        saved.target_genre,
                        Jsonb(saved.references),
                        Jsonb(saved.cluster_dna),
                        spectral,
                        saved.updated_utc,
                    ),
                )

            self._run_neon_op(_upsert)

        self._write_json_palettes([saved, *kept])
        return saved

    def delete_palette(self, palette_id: str) -> bool:
        """Delete a Sound Palette by `palette_id` from JSON mirror and optional Neon table."""
        wanted = palette_id.strip()
        if not wanted:
            return False
        existing = self._read_json_palettes()
        remaining = [p for p in existing if p.palette_id != wanted]
        deleted_local = len(remaining) != len(existing)
        if deleted_local:
            self._write_json_palettes(remaining)

        deleted_neon = False
        if self._dsn:

            def _delete(cur: Any) -> bool:
                cur.execute(
                    "DELETE FROM sound_palettes WHERE palette_id = %s RETURNING palette_id",
                    (wanted,),
                )
                return cur.fetchone() is not None

            deleted_neon = bool(self._run_neon_op(_delete))
        return deleted_local or deleted_neon
