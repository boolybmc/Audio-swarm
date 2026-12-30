"""Producer Taste Profile loader & Keep/Kill Taste Memory store + CLI.

Persists thumbs-up ("keep") and thumbs-down ("kill") producer ratings to:
- `docs/taste_memory.json` (latest 50 entries, strictly secret-free)
- Neon Postgres `producer_taste_memory` table (parameterized SQL, idempotent upsert, fail-soft)

CLI:
    python -m packages.orchestrator.taste_memory record --job-id ... --filename ... --verdict keep
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]

from packages.hive_mind.store import build_neon_conninfo, resolve_neon_dsn
from packages.orchestrator.taste_learner import (
    LearnedProducerProfile,
    learn_producer_taste_profile,
    save_learned_taste_profile,
)

TasteVerdict = Literal["keep", "kill"]

DEFAULT_TASTE_MEMORY_JSON_PATH = Path("docs/taste_memory.json")
MAX_TASTE_MEMORY_ENTRIES = 50


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Walk ancestors safely to locate `config/<filename>` without fixed `parents[N]`."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return Path("/root/config") / filename


DEFAULT_TASTE_PROFILE_PATH = _resolve_config_path("producer_taste.yaml")

CREATE_TASTE_MEMORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS producer_taste_memory (
    feedback_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    track_filename TEXT NOT NULL,
    target_genre TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('keep', 'kill')),
    critic_score DOUBLE PRECISION,
    notes TEXT NOT NULL DEFAULT '',
    engine TEXT NOT NULL DEFAULT '',
    remix_strength DOUBLE PRECISION,
    creative_prompt TEXT NOT NULL DEFAULT '',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    recorded_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    meta JSONB NOT NULL DEFAULT '{}'::jsonb
);
"""
ALTER_TASTE_MEMORY_META_SQL = (
    "ALTER TABLE producer_taste_memory "
    "ADD COLUMN IF NOT EXISTS meta JSONB NOT NULL DEFAULT '{}'::jsonb;"
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ghp_|github_pat_|AIzaSy|sk-)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?://[^\s'\"<>]+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(
        r"(?:api_key|token|secret|password|refresh_token)=[^&\s'\"]+",
        re.IGNORECASE,
    ),
)


def _scrub_text(raw: str, max_len: int = 500) -> str:
    cleaned = " ".join(str(raw or "").split())
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("<redacted>", cleaned)
    if len(cleaned) <= max_len:
        return cleaned
    trimmed = cleaned[:max_len]
    cut = trimmed.rfind(" ")
    if cut >= int(max_len * 0.65):
        trimmed = trimmed[:cut]
    return trimmed.rstrip(" ,;:-/")


@dataclass(frozen=True)
class GenreBpmWindow:
    """Preferred BPM & swing window for a single club genre."""

    min_bpm: float
    max_bpm: float
    sweet_spot_bpm: float
    target_swing_pct: float = 56.0


@dataclass(frozen=True)
class ProducerTasteProfile:
    """Typed producer taste profile loaded from `config/producer_taste.yaml`."""

    profile_version: str = "2026.12"
    pass_score_threshold: float = 8.5
    default_max_attempts: int = 4
    max_attempts_cap: int = 5
    default_target_tracks: int = 2
    max_target_tracks_cap: int = 3
    default_session_budget_cap_usd: float = 1.50
    timid_remix_clap2_threshold: float = 0.94
    preferred_genres: tuple[str, ...] = ("uk_garage", "speed_garage", "bassline", "tech_house")
    bpm_windows: dict[str, GenreBpmWindow] = field(
        default_factory=lambda: {
            "uk_garage": GenreBpmWindow(130.0, 136.0, 132.0, 58.0),
            "speed_garage": GenreBpmWindow(134.0, 142.0, 136.0, 56.0),
            "bassline": GenreBpmWindow(136.0, 142.0, 138.0, 54.0),
            "tech_house": GenreBpmWindow(126.0, 130.0, 128.0, 52.0),
        }
    )
    axis_weights: dict[str, float] = field(
        default_factory=lambda: {
            "groove_pocket": 0.25,
            "transformation_originality": 0.25,
            "mix_artifact_audit": 0.20,
            "arrangement_energy_arc": 0.15,
            "dj_playability": 0.15,
        }
    )
    club_priorities: tuple[str, ...] = ()
    hard_red_flags: tuple[str, ...] = (
        "vocal_bleed",
        "metallic_artifacts",
        "timid_remix",
        "sub_phase_collapse",
        "clipping_or_squashed",
    )

    def clamp_max_attempts(self, value: int | None) -> int:
        raw = self.default_max_attempts if value is None else int(value)
        return max(1, min(self.max_attempts_cap, raw))

    def clamp_target_tracks(self, value: int | None) -> int:
        raw = self.default_target_tracks if value is None else int(value)
        return max(1, min(self.max_target_tracks_cap, raw))

    def bpm_window_for(self, genre: str) -> GenreBpmWindow:
        key = (genre or "uk_garage").strip().lower()
        return self.bpm_windows.get(key, GenreBpmWindow(126.0, 142.0, 132.0, 56.0))


def load_producer_taste_profile(path: Path | None = None) -> ProducerTasteProfile:
    """Load `config/producer_taste.yaml` with safe defaults if missing."""
    resolved = path if path is not None else DEFAULT_TASTE_PROFILE_PATH
    if path is None and not resolved.is_file():
        return ProducerTasteProfile()
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}

    windows: dict[str, GenreBpmWindow] = {}
    raw_windows = raw.get("bpm_windows") or {}
    if isinstance(raw_windows, Mapping):
        for genre, cfg in raw_windows.items():
            if isinstance(cfg, Mapping):
                windows[str(genre).strip().lower()] = GenreBpmWindow(
                    min_bpm=float(cfg.get("min_bpm", 126.0)),
                    max_bpm=float(cfg.get("max_bpm", 142.0)),
                    sweet_spot_bpm=float(cfg.get("sweet_spot_bpm", 132.0)),
                    target_swing_pct=float(cfg.get("target_swing_pct", 56.0)),
                )

    raw_weights = raw.get("axis_weights") or {}
    weights: dict[str, float] = {}
    if isinstance(raw_weights, Mapping):
        for axis, val in raw_weights.items():
            weights[str(axis)] = max(0.0, float(val))
    weight_total = sum(weights.values())
    if weight_total > 0.0:
        weights = {k: round(v / weight_total, 4) for k, v in weights.items()}
    else:
        weights = {
            "groove_pocket": 0.25,
            "transformation_originality": 0.25,
            "mix_artifact_audit": 0.20,
            "arrangement_energy_arc": 0.15,
            "dj_playability": 0.15,
        }

    red_flags: list[str] = []
    for item in raw.get("hard_red_flags") or []:
        if isinstance(item, Mapping) and item.get("id"):
            red_flags.append(str(item["id"]).strip())
        elif isinstance(item, str) and item.strip():
            red_flags.append(item.strip())

    return ProducerTasteProfile(
        profile_version=str(raw.get("profile_version", "2026.12")),
        pass_score_threshold=float(raw.get("pass_score_threshold", 8.5)),
        default_max_attempts=int(raw.get("default_max_attempts", 4)),
        max_attempts_cap=min(5, max(1, int(raw.get("max_attempts_cap", 5)))),
        default_target_tracks=int(raw.get("default_target_tracks", 2)),
        max_target_tracks_cap=min(3, max(1, int(raw.get("max_target_tracks_cap", 3)))),
        default_session_budget_cap_usd=float(raw.get("default_session_budget_cap_usd", 1.50)),
        timid_remix_clap2_threshold=float(raw.get("timid_remix_clap2_threshold", 0.94)),
        preferred_genres=tuple(
            str(g).strip().lower()
            for g in (
                raw.get("preferred_genres")
                or ("uk_garage", "speed_garage", "bassline", "tech_house")
            )
        ),
        bpm_windows=windows or ProducerTasteProfile().bpm_windows,
        axis_weights=weights,
        club_priorities=tuple(str(p).strip() for p in (raw.get("club_priorities") or [])),
        hard_red_flags=tuple(red_flags) if red_flags else ProducerTasteProfile().hard_red_flags,
    )


def _compute_feedback_id(job_id: str, track_filename: str, verdict: str) -> str:
    seed = f"{job_id.strip().lower()}::{track_filename.strip().lower()}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"fb-{digest}-{verdict[:1]}" if not job_id.strip() else f"fb-{digest}"


def _clean_dsp_signature(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    cleaned: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or v is None:
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            continue
        if num == num and abs(num) != float("inf"):
            cleaned[_scrub_text(str(k), max_len=40)] = round(num, 5)
    return cleaned


def _parse_optional_bool(raw: Any) -> bool | None:
    if raw is None or isinstance(raw, bool):
        return raw
    txt = str(raw).strip().lower()
    if not txt:
        return None
    if txt in ("1", "true", "yes", "on"):
        return True
    if txt in ("0", "false", "no", "off"):
        return False
    return None


@dataclass(frozen=True)
class TasteFeedbackEntry:
    """Single secret-free producer Keep/Kill feedback item."""

    feedback_id: str
    job_id: str
    track_filename: str
    target_genre: str
    verdict: TasteVerdict
    critic_score: float | None = None
    notes: str = ""
    engine: str = ""
    remix_strength: float | None = None
    creative_prompt: str = ""
    tags: tuple[str, ...] = ()
    recorded_utc: str = ""
    dsp_signature: dict[str, float] = field(default_factory=dict)
    lora_adapter_name: str = ""
    pre_clean_vocals: bool | None = None
    stemfx_transfer: bool | None = None
    quality_mode: str = ""
    signal_source: str = "explicit_user"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "feedback_id": self.feedback_id,
            "job_id": self.job_id,
            "track_filename": self.track_filename,
            "target_genre": self.target_genre,
            "verdict": self.verdict,
            "critic_score": (
                round(float(self.critic_score), 3) if self.critic_score is not None else None
            ),
            "notes": _scrub_text(self.notes),
            "engine": _scrub_text(self.engine, max_len=80),
            "remix_strength": (
                round(float(self.remix_strength), 3) if self.remix_strength is not None else None
            ),
            "creative_prompt": _scrub_text(self.creative_prompt, max_len=300),
            "tags": [_scrub_text(t, max_len=40) for t in self.tags[:12]],
            "recorded_utc": self.recorded_utc,
            "signal_source": _scrub_text(self.signal_source or "explicit_user", max_len=40),
        }
        if self.dsp_signature:
            payload["dsp_signature"] = _clean_dsp_signature(self.dsp_signature)
        if self.lora_adapter_name:
            payload["lora_adapter_name"] = _scrub_text(self.lora_adapter_name, max_len=80)
        if self.pre_clean_vocals is not None:
            payload["pre_clean_vocals"] = bool(self.pre_clean_vocals)
        if self.stemfx_transfer is not None:
            payload["stemfx_transfer"] = bool(self.stemfx_transfer)
        if self.quality_mode:
            payload["quality_mode"] = _scrub_text(self.quality_mode, max_len=32)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TasteFeedbackEntry:
        raw_verdict = str(data.get("verdict") or "kill").strip().lower()
        verdict: TasteVerdict = (
            "keep" if raw_verdict in ("keep", "up", "thumbs_up", "1") else "kill"
        )
        job_id = _scrub_text(str(data.get("job_id") or "manual"), max_len=100)
        filename = _scrub_text(
            str(data.get("track_filename") or data.get("filename") or "unknown.wav"),
            max_len=200,
        )
        fb_id = str(data.get("feedback_id") or "").strip() or _compute_feedback_id(
            job_id, filename, verdict
        )
        raw_score = data.get("critic_score")
        critic_score = (
            float(raw_score) if raw_score is not None and str(raw_score).strip() else None
        )
        raw_strength = data.get("remix_strength")
        remix_strength = (
            float(raw_strength) if raw_strength is not None and str(raw_strength).strip() else None
        )
        raw_tags = data.get("tags") or []
        tags_tuple: tuple[str, ...]
        if isinstance(raw_tags, str):
            tags_tuple = tuple(
                _scrub_text(tok, max_len=40) for tok in raw_tags.split(",") if tok.strip()
            )
        elif isinstance(raw_tags, Sequence):
            tags_tuple = tuple(_scrub_text(str(t), max_len=40) for t in raw_tags if str(t).strip())
        else:
            tags_tuple = ()
        recorded_utc = str(
            data.get("recorded_utc") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        raw_meta = data.get("meta")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        dsp_sig = _clean_dsp_signature(data.get("dsp_signature") or meta.get("dsp_signature"))
        lora_name = _scrub_text(
            str(data.get("lora_adapter_name") or meta.get("lora_adapter_name") or ""),
            max_len=80,
        )
        pre_clean = _parse_optional_bool(
            data.get("pre_clean_vocals")
            if "pre_clean_vocals" in data
            else meta.get("pre_clean_vocals")
        )
        stemfx = _parse_optional_bool(
            data.get("stemfx_transfer")
            if "stemfx_transfer" in data
            else meta.get("stemfx_transfer")
        )
        q_mode = _scrub_text(
            str(data.get("quality_mode") or meta.get("quality_mode") or ""), max_len=32
        )
        sig_src = _scrub_text(
            str(data.get("signal_source") or meta.get("signal_source") or "explicit_user"),
            max_len=40,
        )
        return cls(
            feedback_id=fb_id,
            job_id=job_id,
            track_filename=filename,
            target_genre=_scrub_text(str(data.get("target_genre") or "uk_garage"), max_len=60),
            verdict=verdict,
            critic_score=critic_score,
            notes=_scrub_text(str(data.get("notes") or "")),
            engine=_scrub_text(str(data.get("engine") or ""), max_len=80),
            remix_strength=remix_strength,
            creative_prompt=_scrub_text(str(data.get("creative_prompt") or ""), max_len=300),
            tags=tags_tuple,
            recorded_utc=recorded_utc,
            dsp_signature=dsp_sig,
            lora_adapter_name=lora_name,
            pre_clean_vocals=pre_clean,
            stemfx_transfer=stemfx,
            quality_mode=q_mode,
            signal_source=sig_src or "explicit_user",
        )


class TasteMemoryStore:
    """Manages Keep/Kill producer feedback in `docs/taste_memory.json` + optional Neon Postgres."""

    def __init__(
        self,
        *,
        json_path: Path = DEFAULT_TASTE_MEMORY_JSON_PATH,
        learned_profile_path: Path | None = None,
        dsn: str | None = None,
        env: Mapping[str, str] | None = None,
        max_entries: int = MAX_TASTE_MEMORY_ENTRIES,
        neon_runner: Any = None,
    ) -> None:
        self.json_path = json_path
        if learned_profile_path is not None:
            self.learned_profile_path: Path | None = learned_profile_path
        elif json_path.name == "taste_memory.json":
            self.learned_profile_path = json_path.parent / "taste_profile_learned.json"
        else:
            self.learned_profile_path = None
        self.max_entries = max(1, int(max_entries))
        self._neon_runner = neon_runner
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
        return bool(self._dsn) or self._neon_runner is not None

    def _read_json_entries(self) -> list[TasteFeedbackEntry]:
        if not self.json_path.is_file():
            return []
        try:
            parsed = json.loads(self.json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

        raw_list: list[Any]
        if isinstance(parsed, dict) and isinstance(parsed.get("entries"), list):
            raw_list = parsed["entries"]
        elif isinstance(parsed, list):
            raw_list = parsed
        else:
            return []

        entries = [
            TasteFeedbackEntry.from_dict(item) for item in raw_list if isinstance(item, Mapping)
        ]
        entries.sort(key=lambda e: e.recorded_utc, reverse=True)
        return entries[: self.max_entries]

    def _write_json_entries(self, entries: Sequence[TasteFeedbackEntry]) -> Path:
        ordered = sorted(entries, key=lambda e: e.recorded_utc, reverse=True)[: self.max_entries]
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        doc = {
            "schema_version": "1.0",
            "max_entries": self.max_entries,
            "updated_utc": ordered[0].recorded_utc if ordered else now_utc,
            "entries": [entry.to_dict() for entry in ordered],
        }
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return self.json_path

    def _run_neon_op(self, fn: Any) -> Any:
        if self._neon_runner is not None:
            try:
                return self._neon_runner(fn)
            except Exception:
                return None
        if not self._dsn:
            return None
        try:
            import psycopg

            conninfo = build_neon_conninfo(self._dsn)
            with psycopg.connect(conninfo, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(CREATE_TASTE_MEMORY_TABLE_SQL)
                with contextlib.suppress(Exception):
                    cur.execute(ALTER_TASTE_MEMORY_META_SQL)
                return fn(cur)
        except Exception:
            return None

    def get_learned_profile(self, limit: int = MAX_TASTE_MEMORY_ENTRIES) -> LearnedProducerProfile:
        """Compute the live quantitative `LearnedProducerProfile` from recorded feedback."""
        entries = self.list_feedback(limit=limit)
        return learn_producer_taste_profile(entries, base_profile=load_producer_taste_profile())

    def record_feedback(
        self,
        *,
        job_id: str,
        track_filename: str,
        verdict: str,
        target_genre: str = "uk_garage",
        critic_score: float | None = None,
        notes: str = "",
        engine: str = "",
        remix_strength: float | None = None,
        creative_prompt: str = "",
        tags: Sequence[str] | str = (),
        feedback_id: str | None = None,
        recorded_utc: str | None = None,
        dsp_signature: Mapping[str, float] | None = None,
        lora_adapter_name: str = "",
        pre_clean_vocals: bool | None = None,
        stemfx_transfer: bool | None = None,
        quality_mode: str = "",
        signal_source: str = "explicit_user",
    ) -> TasteFeedbackEntry:
        """Persist a Keep/Kill rating idempotently to JSON (cap 50) & optional Neon Postgres."""
        raw_v = str(verdict or "").strip().lower()
        if raw_v not in ("keep", "kill"):
            raise ValueError(f"verdict must be 'keep' or 'kill'; got '{verdict}'")
        typed_verdict: TasteVerdict = "keep" if raw_v == "keep" else "kill"

        clean_job = _scrub_text(job_id.strip() or "manual", max_len=100)
        clean_file = _scrub_text(track_filename.strip() or "unknown.wav", max_len=200)
        resolved_id = (feedback_id or "").strip() or _compute_feedback_id(
            clean_job, clean_file, typed_verdict
        )
        ts = recorded_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        entry = TasteFeedbackEntry.from_dict(
            {
                "feedback_id": resolved_id,
                "job_id": clean_job,
                "track_filename": clean_file,
                "target_genre": target_genre,
                "verdict": typed_verdict,
                "critic_score": critic_score,
                "notes": notes,
                "engine": engine,
                "remix_strength": remix_strength,
                "creative_prompt": creative_prompt,
                "tags": tags,
                "recorded_utc": ts,
                "dsp_signature": dict(dsp_signature or {}),
                "lora_adapter_name": lora_adapter_name,
                "pre_clean_vocals": pre_clean_vocals,
                "stemfx_transfer": stemfx_transfer,
                "quality_mode": quality_mode,
                "signal_source": signal_source,
            }
        )

        # Idempotent upsert in Neon Postgres using parameterized SQL (fail-soft)
        if self.neon_enabled:
            meta_dict: dict[str, Any] = {"signal_source": entry.signal_source}
            if entry.dsp_signature:
                meta_dict["dsp_signature"] = entry.dsp_signature
            if entry.lora_adapter_name:
                meta_dict["lora_adapter_name"] = entry.lora_adapter_name
            if entry.pre_clean_vocals is not None:
                meta_dict["pre_clean_vocals"] = entry.pre_clean_vocals
            if entry.stemfx_transfer is not None:
                meta_dict["stemfx_transfer"] = entry.stemfx_transfer
            if entry.quality_mode:
                meta_dict["quality_mode"] = entry.quality_mode

            def _upsert(cur: Any) -> None:
                try:
                    from psycopg.types.json import Jsonb

                    tags_param: Any = Jsonb(list(entry.tags))
                    meta_param: Any = Jsonb(meta_dict)
                except Exception:
                    tags_param = json.dumps(list(entry.tags))
                    meta_param = json.dumps(meta_dict)
                cur.execute(
                    """
                    INSERT INTO producer_taste_memory (
                        feedback_id, job_id, track_filename, target_genre, verdict,
                        critic_score, notes, engine, remix_strength, creative_prompt,
                        tags, recorded_utc, meta
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (feedback_id) DO UPDATE SET
                        verdict = EXCLUDED.verdict,
                        critic_score = EXCLUDED.critic_score,
                        notes = EXCLUDED.notes,
                        engine = EXCLUDED.engine,
                        remix_strength = EXCLUDED.remix_strength,
                        creative_prompt = EXCLUDED.creative_prompt,
                        tags = EXCLUDED.tags,
                        recorded_utc = EXCLUDED.recorded_utc,
                        meta = EXCLUDED.meta
                    """,
                    (
                        entry.feedback_id,
                        entry.job_id,
                        entry.track_filename,
                        entry.target_genre,
                        entry.verdict,
                        entry.critic_score,
                        entry.notes,
                        entry.engine,
                        entry.remix_strength,
                        entry.creative_prompt,
                        tags_param,
                        entry.recorded_utc,
                        meta_param,
                    ),
                )

            self._run_neon_op(_upsert)

        existing = [e for e in self._read_json_entries() if e.feedback_id != entry.feedback_id]
        merged = [entry, *existing]
        self._write_json_entries(merged)

        # Auto-recompute and persist learned producer profile fail-soft
        if self.learned_profile_path is not None:
            try:
                learned = learn_producer_taste_profile(
                    merged, base_profile=load_producer_taste_profile()
                )
                save_learned_taste_profile(learned, self.learned_profile_path)
            except Exception:
                pass
        return entry

    def list_feedback(self, limit: int = MAX_TASTE_MEMORY_ENTRIES) -> list[TasteFeedbackEntry]:
        """Return newest-first feedback entries, merging optional Neon records fail-soft."""
        bounded = max(1, min(self.max_entries, int(limit)))
        by_id: dict[str, TasteFeedbackEntry] = {e.feedback_id: e for e in self._read_json_entries()}

        if self.neon_enabled:

            def _fetch(cur: Any) -> list[TasteFeedbackEntry]:
                cur.execute(
                    """
                    SELECT feedback_id, job_id, track_filename, target_genre, verdict,
                           critic_score, notes, engine, remix_strength, creative_prompt,
                           tags, recorded_utc, meta
                    FROM producer_taste_memory
                    ORDER BY recorded_utc DESC
                    LIMIT %s
                    """,
                    (bounded,),
                )
                rows = cur.fetchall() or []
                loaded: list[TasteFeedbackEntry] = []
                for row in rows:
                    (
                        fb_id,
                        jid,
                        fname,
                        genre,
                        verdict,
                        c_score,
                        notes,
                        engine,
                        r_strength,
                        prompt,
                        tags,
                        recorded,
                    ) = row[:12]
                    raw_meta = row[12] if len(row) > 12 else {}
                    meta_obj = (
                        json.loads(raw_meta)
                        if isinstance(raw_meta, str)
                        else (raw_meta if isinstance(raw_meta, Mapping) else {})
                    )
                    ts = (
                        recorded.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if hasattr(recorded, "astimezone")
                        else str(recorded)
                    )
                    loaded.append(
                        TasteFeedbackEntry.from_dict(
                            {
                                "feedback_id": str(fb_id),
                                "job_id": str(jid),
                                "track_filename": str(fname),
                                "target_genre": str(genre),
                                "verdict": str(verdict),
                                "critic_score": c_score,
                                "notes": str(notes or ""),
                                "engine": str(engine or ""),
                                "remix_strength": r_strength,
                                "creative_prompt": str(prompt or ""),
                                "tags": tags if isinstance(tags, list) else [],
                                "recorded_utc": ts,
                                "meta": meta_obj,
                            }
                        )
                    )
                return loaded

            neon_entries = self._run_neon_op(_fetch)
            if isinstance(neon_entries, list):
                for item in neon_entries:
                    prev = by_id.get(item.feedback_id)
                    if prev is None or item.recorded_utc >= prev.recorded_utc:
                        by_id[item.feedback_id] = item

        ordered = sorted(by_id.values(), key=lambda e: e.recorded_utc, reverse=True)
        return ordered[:bounded]

    def summarize_taste_context(self, limit: int = 20) -> str:
        """Return a concise producer taste memory summary for prompt & critic steering."""
        entries = self.list_feedback(limit=limit)
        if not entries:
            return (
                "No prior Keep/Kill producer feedback recorded yet; follow "
                "config/producer_taste.yaml (>= 8.5/10 pass bar, tight mono sub <120 Hz, "
                "bold remix transformation, zero bleed)."
            )

        keeps = [e for e in entries if e.verdict == "keep"]
        kills = [e for e in entries if e.verdict == "kill"]

        parts: list[str] = [
            f"Producer Taste Memory (last {len(entries)} ratings: "
            f"{len(keeps)} KEEP, {len(kills)} KILL)."
        ]
        if keeps:
            keep_notes = [
                f"{e.track_filename} [{e.target_genre}"
                + (f", strength={e.remix_strength:g}" if e.remix_strength is not None else "")
                + (f", note='{e.notes}'" if e.notes else "")
                + "]"
                for e in keeps[:6]
            ]
            parts.append("KEEP patterns: " + "; ".join(keep_notes) + ".")
        if kills:
            kill_notes = [
                f"{e.track_filename} [{e.target_genre}"
                + (f", strength={e.remix_strength:g}" if e.remix_strength is not None else "")
                + (f", avoid='{e.notes}'" if e.notes else "")
                + "]"
                for e in kills[:6]
            ]
            parts.append("KILL / AVOID patterns: " + "; ".join(kill_notes) + ".")
        return " ".join(parts)


def summarize_taste_context(
    limit: int = 20,
    *,
    json_path: Path = DEFAULT_TASTE_MEMORY_JSON_PATH,
    dsn: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Module-level convenience wrapper returning concise producer Keep/Kill memory summary."""
    store = TasteMemoryStore(json_path=json_path, dsn=dsn, env=env)
    return store.summarize_taste_context(limit=limit)


def _parse_optional_float(raw: str) -> float | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    return float(cleaned)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `python -m packages.orchestrator.taste_memory record ...`."""
    parser = argparse.ArgumentParser(description="Audio-swarm Producer Taste Memory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Record a Keep or Kill producer rating")
    rec.add_argument("--job-id", required=True)
    rec.add_argument("--filename", "--track-filename", dest="track_filename", required=True)
    rec.add_argument("--verdict", required=True, choices=["keep", "kill"])
    rec.add_argument("--genre", "--target-genre", dest="target_genre", default="uk_garage")
    rec.add_argument("--critic-score", default="")
    rec.add_argument("--notes", default="")
    rec.add_argument("--engine", default="")
    rec.add_argument("--remix-strength", default="")
    rec.add_argument("--creative-prompt", default="")
    rec.add_argument("--tags", default="")
    rec.add_argument("--feedback-id", default="")
    rec.add_argument("--json-path", default=str(DEFAULT_TASTE_MEMORY_JSON_PATH))

    summ = sub.add_parser("summary", help="Print producer taste memory summary")
    summ.add_argument("--limit", type=int, default=20)
    summ.add_argument("--json-path", default=str(DEFAULT_TASTE_MEMORY_JSON_PATH))

    args = parser.parse_args(list(argv) if argv is not None else None)
    store = TasteMemoryStore(json_path=Path(str(args.json_path)))

    if args.command == "record":
        entry = store.record_feedback(
            job_id=str(args.job_id),
            track_filename=str(args.track_filename),
            verdict=str(args.verdict),
            target_genre=str(args.target_genre),
            critic_score=_parse_optional_float(str(args.critic_score)),
            notes=str(args.notes),
            engine=str(args.engine),
            remix_strength=_parse_optional_float(str(args.remix_strength)),
            creative_prompt=str(args.creative_prompt),
            tags=str(args.tags),
            feedback_id=str(args.feedback_id) or None,
        )
        print(
            f"Recorded taste feedback {entry.feedback_id}: "
            f"verdict={entry.verdict} track={entry.track_filename} genre={entry.target_genre}"
        )
        return 0

    if args.command == "summary":
        print(store.summarize_taste_context(limit=int(args.limit)))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
