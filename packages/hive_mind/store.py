"""Neon Serverless Postgres + pgvector repository layer for the Hive Mind.

Provides synchronous (`HiveMindStore`) and asynchronous (`AsyncHiveMindStore`)
repositories with atomic TTL job leases, genre recipe seeding/similarity search,
and CriticVerdict reward logging.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID, uuid4

import psycopg
from pgvector.psycopg import register_vector, register_vector_async
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.types.json import Jsonb

from packages.contracts import CriticVerdict, GenreRecipe, JobTicket, TargetGenre

_T = TypeVar("_T")

DEFAULT_NEON_CONNECT_TIMEOUT_SEC = 15
DEFAULT_NEON_KEEPALIVE_IDLE_SEC = 30
DEFAULT_NEON_KEEPALIVE_INTERVAL_SEC = 10
DEFAULT_NEON_KEEPALIVE_COUNT = 3
_TRANSIENT_CONNECTION_MARKERS: tuple[str, ...] = (
    "ssl connection has been closed",
    "consuming input failed",
    "connection is closed",
    "server closed the connection",
    "terminating connection",
    "connection reset",
    "broken pipe",
    "eof detected",
)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DEFAULT_GENRE_RECIPES_PATH = Path(__file__).resolve().parents[2] / "config" / "genre_recipes.json"

_JOB_TICKET_COLUMNS = (
    "job_id, track_id, status, compute_tier, lease_owner, "
    "lease_expires_at, retry_count, estimated_cost_usd, output_artifacts"
)

_RECIPE_COLUMNS = (
    "recipe_id, genre, source_url, bpm_min, bpm_max, swing_pct_min, swing_pct_max, "
    "target_lufs, drum_pattern_notes, bass_synth_patch, mixing_chain, "
    "arrangement_bars, embedding"
)

_UPSERT_JOB_TICKET_SQL = f"""
INSERT INTO job_tickets (
    job_id, track_id, status, compute_tier, lease_owner,
    lease_expires_at, retry_count, estimated_cost_usd, output_artifacts
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (job_id) DO UPDATE SET
    track_id = EXCLUDED.track_id,
    status = EXCLUDED.status,
    compute_tier = EXCLUDED.compute_tier,
    lease_owner = EXCLUDED.lease_owner,
    lease_expires_at = EXCLUDED.lease_expires_at,
    retry_count = EXCLUDED.retry_count,
    estimated_cost_usd = EXCLUDED.estimated_cost_usd,
    output_artifacts = EXCLUDED.output_artifacts,
    updated_at = NOW()
RETURNING {_JOB_TICKET_COLUMNS};
"""

_ACQUIRE_LEASE_SQL = f"""
UPDATE job_tickets
SET lease_owner = %s,
    lease_expires_at = %s,
    updated_at = NOW()
WHERE job_id = %s
  AND (
      lease_owner IS NULL
      OR lease_expires_at IS NULL
      OR lease_expires_at <= %s
      OR lease_owner = %s
  )
RETURNING {_JOB_TICKET_COLUMNS};
"""

_RENEW_LEASE_SQL = f"""
UPDATE job_tickets
SET lease_expires_at = %s,
    updated_at = NOW()
WHERE job_id = %s
  AND lease_owner = %s
  AND (lease_expires_at IS NULL OR lease_expires_at > %s)
RETURNING {_JOB_TICKET_COLUMNS};
"""

_RELEASE_LEASE_SQL = """
UPDATE job_tickets
SET lease_owner = NULL,
    lease_expires_at = NULL,
    updated_at = NOW()
WHERE job_id = %s
  AND lease_owner = %s
RETURNING job_id;
"""

_UPSERT_RECIPE_SQL = f"""
INSERT INTO genre_recipes (
    recipe_id, genre, source_url, bpm_min, bpm_max, swing_pct_min, swing_pct_max,
    target_lufs, drum_pattern_notes, bass_synth_patch, mixing_chain,
    arrangement_bars, embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (recipe_id) DO UPDATE SET
    genre = EXCLUDED.genre,
    source_url = EXCLUDED.source_url,
    bpm_min = EXCLUDED.bpm_min,
    bpm_max = EXCLUDED.bpm_max,
    swing_pct_min = EXCLUDED.swing_pct_min,
    swing_pct_max = EXCLUDED.swing_pct_max,
    target_lufs = EXCLUDED.target_lufs,
    drum_pattern_notes = EXCLUDED.drum_pattern_notes,
    bass_synth_patch = EXCLUDED.bass_synth_patch,
    mixing_chain = EXCLUDED.mixing_chain,
    arrangement_bars = EXCLUDED.arrangement_bars,
    embedding = EXCLUDED.embedding,
    updated_at = NOW()
RETURNING {_RECIPE_COLUMNS};
"""

_SEARCH_SIMILAR_ALL_SQL = f"""
SELECT {_RECIPE_COLUMNS},
       (1.0 - (embedding <=> %s::vector)) AS cosine_similarity
FROM genre_recipes
WHERE embedding IS NOT NULL
ORDER BY embedding <=> %s::vector ASC
LIMIT %s;
"""

_SEARCH_SIMILAR_BY_GENRE_SQL = f"""
SELECT {_RECIPE_COLUMNS},
       (1.0 - (embedding <=> %s::vector)) AS cosine_similarity
FROM genre_recipes
WHERE embedding IS NOT NULL
  AND genre = %s
ORDER BY embedding <=> %s::vector ASC
LIMIT %s;
"""

_INSERT_CRITIC_REWARD_SQL = """
INSERT INTO critic_rewards (
    reward_id, job_id, recipe_id, dsp_hard_pass, dsp_failures,
    clap2_anchor_sim, clap2_text_sim, gemini_structure_score,
    composite_score, accepted, actionable_feedback
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
RETURNING reward_id;
"""

_SELECT_REWARDS_BASE_SQL = """
SELECT dsp_hard_pass, dsp_failures, clap2_anchor_sim, clap2_text_sim,
       gemini_structure_score, composite_score, accepted, actionable_feedback
FROM critic_rewards
"""


class LeaseConflictError(RuntimeError):
    """Raised when a job lease is already held by another active worker."""


def load_schema_sql(schema_path: Path = SCHEMA_PATH) -> str:
    """Read the Hive Mind Neon Postgres + pgvector SQL schema."""
    return schema_path.read_text(encoding="utf-8")


def load_seed_recipes(json_path: Path | None = None) -> list[GenreRecipe]:
    """Load and validate seed `GenreRecipe` records from `config/genre_recipes.json`."""
    resolved = json_path if json_path is not None else DEFAULT_GENRE_RECIPES_PATH
    raw_items = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected a JSON array of genre recipes in {resolved}")
    return [GenreRecipe.model_validate(item) for item in raw_items]


def format_pgvector(values: Sequence[float] | None) -> str | None:
    """Serialize a float sequence into pgvector literal notation `[v1,v2,...]`."""
    if values is None:
        return None
    if len(values) == 0:
        raise ValueError("pgvector embedding cannot be empty")
    return "[" + ",".join(f"{float(v):.8g}" for v in values) + "]"


def _parse_pgvector(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip().strip("[]")
        if not stripped:
            return None
        return [float(part.strip()) for part in stripped.split(",")]
    if isinstance(raw, Sequence):
        return [float(v) for v in raw]
    if hasattr(raw, "tolist"):
        return [float(v) for v in raw.tolist()]
    raise TypeError(f"Unsupported pgvector value type: {type(raw)!r}")


def _parse_json_field(raw: Any) -> Any:
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _row_to_job_ticket(row: Sequence[Any] | Mapping[str, Any]) -> JobTicket:
    if isinstance(row, Mapping):
        return JobTicket(
            job_id=UUID(str(row["job_id"])),
            track_id=UUID(str(row["track_id"])),
            status=row["status"],
            compute_tier=row["compute_tier"],
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            retry_count=int(row["retry_count"]),
            estimated_cost_usd=float(row["estimated_cost_usd"]),
            output_artifacts=dict(_parse_json_field(row["output_artifacts"]) or {}),
        )

    return JobTicket(
        job_id=UUID(str(row[0])),
        track_id=UUID(str(row[1])),
        status=row[2],
        compute_tier=row[3],
        lease_owner=row[4],
        lease_expires_at=row[5],
        retry_count=int(row[6]),
        estimated_cost_usd=float(row[7]),
        output_artifacts=dict(_parse_json_field(row[8]) or {}),
    )


def _row_to_genre_recipe(row: Sequence[Any] | Mapping[str, Any]) -> GenreRecipe:
    if isinstance(row, Mapping):
        return GenreRecipe(
            recipe_id=UUID(str(row["recipe_id"])),
            genre=row["genre"],
            source_url=str(row["source_url"]),
            bpm_range=(float(row["bpm_min"]), float(row["bpm_max"])),
            swing_pct_range=(float(row["swing_pct_min"]), float(row["swing_pct_max"])),
            target_lufs=float(row["target_lufs"]),
            drum_pattern_notes=str(row["drum_pattern_notes"]),
            bass_synth_patch=dict(_parse_json_field(row["bass_synth_patch"])),
            mixing_chain=list(_parse_json_field(row["mixing_chain"])),
            arrangement_bars=dict(_parse_json_field(row["arrangement_bars"])),
            embedding=_parse_pgvector(row.get("embedding")),
        )

    return GenreRecipe(
        recipe_id=UUID(str(row[0])),
        genre=row[1],
        source_url=str(row[2]),
        bpm_range=(float(row[3]), float(row[4])),
        swing_pct_range=(float(row[5]), float(row[6])),
        target_lufs=float(row[7]),
        drum_pattern_notes=str(row[8]),
        bass_synth_patch=dict(_parse_json_field(row[9])),
        mixing_chain=list(_parse_json_field(row[10])),
        arrangement_bars=dict(_parse_json_field(row[11])),
        embedding=_parse_pgvector(row[12]),
    )


def _row_to_critic_verdict(row: Sequence[Any] | Mapping[str, Any]) -> CriticVerdict:
    if isinstance(row, Mapping):
        return CriticVerdict(
            dsp_hard_pass=bool(row["dsp_hard_pass"]),
            dsp_failures=list(_parse_json_field(row["dsp_failures"]) or []),
            clap2_anchor_sim=float(row["clap2_anchor_sim"]),
            clap2_text_sim=float(row["clap2_text_sim"]),
            gemini_structure_score=(
                float(row["gemini_structure_score"])
                if row.get("gemini_structure_score") is not None
                else None
            ),
            composite_score=float(row["composite_score"]),
            accepted=bool(row["accepted"]),
            actionable_feedback=str(row["actionable_feedback"]),
        )

    return CriticVerdict(
        dsp_hard_pass=bool(row[0]),
        dsp_failures=list(_parse_json_field(row[1]) or []),
        clap2_anchor_sim=float(row[2]),
        clap2_text_sim=float(row[3]),
        gemini_structure_score=float(row[4]) if row[4] is not None else None,
        composite_score=float(row[5]),
        accepted=bool(row[6]),
        actionable_feedback=str(row[7]),
    )


def resolve_neon_dsn(env: Mapping[str, str] | None = None) -> str:
    """Resolve the Neon Postgres connection string from `NEON_DATABASE_URL` or `DATABASE_URL`."""
    source = env if env is not None else os.environ
    dsn = (source.get("NEON_DATABASE_URL") or source.get("DATABASE_URL") or "").strip()
    if not dsn:
        raise ValueError(
            "Missing required Neon Postgres environment variable: NEON_DATABASE_URL "
            "(or DATABASE_URL)"
        )
    return dsn


def build_neon_conninfo(
    dsn: str,
    *,
    connect_timeout: int = DEFAULT_NEON_CONNECT_TIMEOUT_SEC,
    keepalives: int = 1,
    keepalives_idle: int = DEFAULT_NEON_KEEPALIVE_IDLE_SEC,
    keepalives_interval: int = DEFAULT_NEON_KEEPALIVE_INTERVAL_SEC,
    keepalives_count: int = DEFAULT_NEON_KEEPALIVE_COUNT,
) -> str:
    """Build a Neon-hardened psycopg conninfo string with TCP keepalives and connect timeout."""
    cleaned = dsn.strip()
    if not cleaned:
        raise ValueError("Neon DSN must be non-empty")
    params: dict[str, Any] = conninfo_to_dict(cleaned)
    params.setdefault("connect_timeout", str(connect_timeout))
    params.setdefault("keepalives", str(keepalives))
    params.setdefault("keepalives_idle", str(keepalives_idle))
    params.setdefault("keepalives_interval", str(keepalives_interval))
    params.setdefault("keepalives_count", str(keepalives_count))
    return make_conninfo(**params)


def is_transient_connection_error(exc: BaseException) -> bool:
    """Return True when `exc` indicates a dropped/idle Neon Postgres or SSL socket error."""
    if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_CONNECTION_MARKERS)


def _is_connection_closed(conn: Any) -> bool:
    return bool(getattr(conn, "closed", False) or getattr(conn, "broken", False))


def _configure_sync_connection(conn: psycopg.Connection[Any]) -> None:
    try:
        register_vector(conn)
    except ValueError:
        # Extension may not exist yet on a fresh Neon database prior to apply_schema().
        return


async def _configure_async_connection(conn: psycopg.AsyncConnection[Any]) -> None:
    try:
        await register_vector_async(conn)
    except ValueError:
        return


class HiveMindStore:
    """Synchronous Neon Serverless Postgres + pgvector repository.

    Uses short-lived per-operation connections when configured via `dsn` (so no idle SSL socket
    is held open across Neon's 5-minute auto-suspend boundary) and performs automatic closed
    connection detection + 1 clean reconnect retry on transient `OperationalError` /
    `InterfaceError` / SSL drops.
    """

    def __init__(
        self,
        *,
        dsn: str | None = None,
        pool: Any = None,
        min_size: int = 0,
        max_size: int = 4,
        connect_timeout: int = DEFAULT_NEON_CONNECT_TIMEOUT_SEC,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        _ = (min_size, max_size)
        if pool is None and not dsn:
            raise ValueError("Either dsn or pool must be provided")
        self._pool: Any = pool
        self._owns_pool = False
        self._conninfo: str | None = (
            build_neon_conninfo(str(dsn), connect_timeout=connect_timeout)
            if dsn is not None
            else None
        )
        self._connect_fn: Callable[[str], Any] = (
            connect_fn if connect_fn is not None else psycopg.connect
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        min_size: int = 0,
        max_size: int = 4,
        connect_timeout: int = DEFAULT_NEON_CONNECT_TIMEOUT_SEC,
    ) -> HiveMindStore:
        """Create a `HiveMindStore` using `NEON_DATABASE_URL` (fallback `DATABASE_URL`)."""
        return cls(
            dsn=resolve_neon_dsn(env),
            min_size=min_size,
            max_size=max_size,
            connect_timeout=connect_timeout,
        )

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()

    @contextlib.contextmanager
    def _open_connection(self) -> Iterator[Any]:
        if self._pool is not None:
            with self._pool.connection() as conn:
                yield conn
            return

        if self._conninfo is None:
            raise RuntimeError("HiveMindStore has neither a pool nor a Neon DSN configured")

        conn = self._connect_fn(self._conninfo)
        try:
            if isinstance(conn, psycopg.Connection):
                _configure_sync_connection(conn)
            yield conn
        finally:
            close_fn = getattr(conn, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def _run_with_reconnect(self, operation: Callable[[Any], _T]) -> _T:
        """Run a DB operation on a short-lived connection with 1 clean reconnect retry."""
        for attempt in range(2):
            try:
                with self._open_connection() as conn:
                    if _is_connection_closed(conn):
                        raise psycopg.OperationalError("Neon Postgres connection is closed")
                    return operation(conn)
            except Exception as exc:
                if attempt == 0 and is_transient_connection_error(exc):
                    continue
                raise
        raise RuntimeError("Unreachable reconnect retry state")  # pragma: no cover

    def apply_schema(self, schema_path: Path = SCHEMA_PATH) -> None:
        """Apply `schema.sql` to initialize tables and `pgvector` extension."""
        sql = load_schema_sql(schema_path)

        def _op(conn: Any) -> None:
            with conn.cursor() as cur:
                cur.execute(sql)
                conn.commit()
                if isinstance(conn, psycopg.Connection):
                    register_vector(conn)

        self._run_with_reconnect(_op)

    def upsert_job_ticket(self, ticket: JobTicket) -> JobTicket:
        """Insert or update a `JobTicket` row."""
        params = (
            ticket.job_id,
            ticket.track_id,
            ticket.status,
            ticket.compute_tier,
            ticket.lease_owner,
            ticket.lease_expires_at,
            ticket.retry_count,
            ticket.estimated_cost_usd,
            Jsonb(ticket.output_artifacts),
        )

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_UPSERT_JOB_TICKET_SQL, params)
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)
        if row is None:
            raise RuntimeError(f"Failed to upsert job ticket {ticket.job_id}")
        return _row_to_job_ticket(row)

    def acquire_lease(
        self,
        job_id: UUID,
        owner: str,
        ttl_seconds: int = 300,
        *,
        now: datetime | None = None,
        raise_on_conflict: bool = False,
    ) -> JobTicket | None:
        """Atomically acquire a TTL lease on `job_tickets`, returning None on active conflict."""
        if not owner.strip():
            raise ValueError("Lease owner must be non-empty")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        current_time = now if now is not None else datetime.now(UTC)
        expires_at = current_time + timedelta(seconds=ttl_seconds)

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_ACQUIRE_LEASE_SQL, (owner, expires_at, job_id, current_time, owner))
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)

        if row is None:
            if raise_on_conflict:
                raise LeaseConflictError(
                    f"Job '{job_id}' already holds an active lease by another owner"
                )
            return None
        return _row_to_job_ticket(row)

    def renew_lease(
        self,
        job_id: UUID,
        owner: str,
        ttl_seconds: int = 300,
        *,
        now: datetime | None = None,
    ) -> JobTicket | None:
        """Atomically extend an active lease owned by `owner`."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        current_time = now if now is not None else datetime.now(UTC)
        expires_at = current_time + timedelta(seconds=ttl_seconds)

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_RENEW_LEASE_SQL, (expires_at, job_id, owner, current_time))
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)

        return _row_to_job_ticket(row) if row is not None else None

    def release_lease(self, job_id: UUID, owner: str) -> bool:
        """Release a job lease only if currently owned by `owner`."""

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_RELEASE_LEASE_SQL, (job_id, owner))
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)
        return row is not None

    def upsert_recipe(self, recipe: GenreRecipe) -> GenreRecipe:
        """Insert or update a `GenreRecipe` record (with optional `pgvector` embedding)."""
        params = (
            recipe.recipe_id,
            recipe.genre,
            recipe.source_url,
            recipe.bpm_range[0],
            recipe.bpm_range[1],
            recipe.swing_pct_range[0],
            recipe.swing_pct_range[1],
            recipe.target_lufs,
            recipe.drum_pattern_notes,
            Jsonb(recipe.bass_synth_patch),
            Jsonb(recipe.mixing_chain),
            Jsonb(recipe.arrangement_bars),
            format_pgvector(recipe.embedding),
        )

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_UPSERT_RECIPE_SQL, params)
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)
        if row is None:
            raise RuntimeError(f"Failed to upsert genre recipe {recipe.recipe_id}")
        return _row_to_genre_recipe(row)

    def seed_genre_recipes(self, json_path: Path | None = None) -> list[GenreRecipe]:
        """Seed all recipes from `config/genre_recipes.json` into `genre_recipes`."""
        recipes = load_seed_recipes(json_path)
        return [self.upsert_recipe(recipe) for recipe in recipes]

    def search_similar_recipes(
        self,
        query_embedding: Sequence[float],
        *,
        genre: TargetGenre | None = None,
        limit: int = 5,
    ) -> list[tuple[GenreRecipe, float]]:
        """Retrieve the most similar `GenreRecipe` entries by pgvector cosine similarity."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        vec_literal = format_pgvector(query_embedding)
        if vec_literal is None:
            raise ValueError("query_embedding must be non-empty")

        def _op(conn: Any) -> list[Any]:
            with conn.cursor() as cur:
                if genre is not None:
                    cur.execute(
                        _SEARCH_SIMILAR_BY_GENRE_SQL,
                        (vec_literal, genre, vec_literal, limit),
                    )
                else:
                    cur.execute(_SEARCH_SIMILAR_ALL_SQL, (vec_literal, vec_literal, limit))
                return list(cur.fetchall())

        rows = self._run_with_reconnect(_op)

        results: list[tuple[GenreRecipe, float]] = []
        for row in rows:
            recipe = _row_to_genre_recipe(row)
            similarity = (
                float(row["cosine_similarity"]) if isinstance(row, Mapping) else float(row[13])
            )
            results.append((recipe, similarity))
        return results

    def log_critic_reward(
        self,
        job_id: UUID,
        verdict: CriticVerdict,
        *,
        recipe_id: UUID | None = None,
        reward_id: UUID | None = None,
    ) -> UUID:
        """Persist a `CriticVerdict` outcome into `critic_rewards`."""
        resolved_reward_id = reward_id or uuid4()
        params = (
            resolved_reward_id,
            job_id,
            recipe_id,
            verdict.dsp_hard_pass,
            Jsonb(verdict.dsp_failures),
            verdict.clap2_anchor_sim,
            verdict.clap2_text_sim,
            verdict.gemini_structure_score,
            verdict.composite_score,
            verdict.accepted,
            verdict.actionable_feedback,
        )

        def _op(conn: Any) -> Any:
            with conn.cursor() as cur:
                cur.execute(_INSERT_CRITIC_REWARD_SQL, params)
                row = cur.fetchone()
                conn.commit()
                return row

        row = self._run_with_reconnect(_op)
        if row is None:
            return resolved_reward_id
        return UUID(str(row["reward_id"] if isinstance(row, Mapping) else row[0]))

    def get_recent_rewards(
        self,
        *,
        job_id: UUID | None = None,
        recipe_id: UUID | None = None,
        limit: int = 20,
    ) -> list[CriticVerdict]:
        """Fetch recent `CriticVerdict` records filtered by job or recipe."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("job_id = %s")
            params.append(job_id)
        if recipe_id is not None:
            clauses.append("recipe_id = %s")
            params.append(recipe_id)

        sql = _SELECT_REWARDS_BASE_SQL
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC LIMIT %s;"
        params.append(limit)

        def _op(conn: Any) -> list[Any]:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                return list(cur.fetchall())

        rows = self._run_with_reconnect(_op)

        return [_row_to_critic_verdict(row) for row in rows]


class AsyncHiveMindStore:
    """Asynchronous Neon Serverless Postgres + pgvector repository.

    Uses short-lived per-operation async connections when configured via `dsn` and retries once
    on transient `OperationalError` / `InterfaceError` / SSL disconnects.
    """

    def __init__(
        self,
        *,
        dsn: str | None = None,
        pool: Any = None,
        min_size: int = 0,
        max_size: int = 4,
        connect_timeout: int = DEFAULT_NEON_CONNECT_TIMEOUT_SEC,
        connect_fn: Callable[[str], Awaitable[Any]] | None = None,
    ) -> None:
        _ = (min_size, max_size)
        if pool is None and not dsn:
            raise ValueError("Either dsn or pool must be provided")
        self._pool: Any = pool
        self._owns_pool = False
        self._conninfo: str | None = (
            build_neon_conninfo(str(dsn), connect_timeout=connect_timeout)
            if dsn is not None
            else None
        )
        self._connect_fn: Callable[[str], Awaitable[Any]] = (
            connect_fn if connect_fn is not None else psycopg.AsyncConnection.connect
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        min_size: int = 0,
        max_size: int = 4,
        connect_timeout: int = DEFAULT_NEON_CONNECT_TIMEOUT_SEC,
    ) -> AsyncHiveMindStore:
        """Create an `AsyncHiveMindStore` using `NEON_DATABASE_URL` (fallback `DATABASE_URL`)."""
        return cls(
            dsn=resolve_neon_dsn(env),
            min_size=min_size,
            max_size=max_size,
            connect_timeout=connect_timeout,
        )

    async def open(self) -> None:
        if self._owns_pool and self._pool is not None:
            await self._pool.open()

    async def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            await self._pool.close()

    @contextlib.asynccontextmanager
    async def _open_connection(self) -> AsyncIterator[Any]:
        if self._pool is not None:
            async with self._pool.connection() as conn:
                yield conn
            return

        if self._conninfo is None:
            raise RuntimeError("AsyncHiveMindStore has neither a pool nor a Neon DSN configured")

        conn = await self._connect_fn(self._conninfo)
        try:
            if isinstance(conn, psycopg.AsyncConnection):
                await _configure_async_connection(conn)
            yield conn
        finally:
            close_fn = getattr(conn, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    await close_fn()

    async def _run_with_reconnect(self, operation: Callable[[Any], Awaitable[_T]]) -> _T:
        """Run an async DB operation on a short-lived connection with 1 clean reconnect retry."""
        for attempt in range(2):
            try:
                async with self._open_connection() as conn:
                    if _is_connection_closed(conn):
                        raise psycopg.OperationalError("Neon Postgres connection is closed")
                    return await operation(conn)
            except Exception as exc:
                if attempt == 0 and is_transient_connection_error(exc):
                    continue
                raise
        raise RuntimeError("Unreachable reconnect retry state")  # pragma: no cover

    async def apply_schema(self, schema_path: Path = SCHEMA_PATH) -> None:
        sql = load_schema_sql(schema_path)

        async def _op(conn: Any) -> None:
            async with conn.cursor() as cur:
                await cur.execute(sql)
                await conn.commit()
                if isinstance(conn, psycopg.AsyncConnection):
                    await register_vector_async(conn)

        await self._run_with_reconnect(_op)

    async def upsert_job_ticket(self, ticket: JobTicket) -> JobTicket:
        params = (
            ticket.job_id,
            ticket.track_id,
            ticket.status,
            ticket.compute_tier,
            ticket.lease_owner,
            ticket.lease_expires_at,
            ticket.retry_count,
            ticket.estimated_cost_usd,
            Jsonb(ticket.output_artifacts),
        )

        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(_UPSERT_JOB_TICKET_SQL, params)
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)
        if row is None:
            raise RuntimeError(f"Failed to upsert job ticket {ticket.job_id}")
        return _row_to_job_ticket(row)

    async def acquire_lease(
        self,
        job_id: UUID,
        owner: str,
        ttl_seconds: int = 300,
        *,
        now: datetime | None = None,
        raise_on_conflict: bool = False,
    ) -> JobTicket | None:
        if not owner.strip():
            raise ValueError("Lease owner must be non-empty")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        current_time = now if now is not None else datetime.now(UTC)
        expires_at = current_time + timedelta(seconds=ttl_seconds)

        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(
                    _ACQUIRE_LEASE_SQL, (owner, expires_at, job_id, current_time, owner)
                )
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)

        if row is None:
            if raise_on_conflict:
                raise LeaseConflictError(
                    f"Job '{job_id}' already holds an active lease by another owner"
                )
            return None
        return _row_to_job_ticket(row)

    async def renew_lease(
        self,
        job_id: UUID,
        owner: str,
        ttl_seconds: int = 300,
        *,
        now: datetime | None = None,
    ) -> JobTicket | None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        current_time = now if now is not None else datetime.now(UTC)
        expires_at = current_time + timedelta(seconds=ttl_seconds)

        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(_RENEW_LEASE_SQL, (expires_at, job_id, owner, current_time))
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)

        return _row_to_job_ticket(row) if row is not None else None

    async def release_lease(self, job_id: UUID, owner: str) -> bool:
        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(_RELEASE_LEASE_SQL, (job_id, owner))
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)
        return row is not None

    async def upsert_recipe(self, recipe: GenreRecipe) -> GenreRecipe:
        params = (
            recipe.recipe_id,
            recipe.genre,
            recipe.source_url,
            recipe.bpm_range[0],
            recipe.bpm_range[1],
            recipe.swing_pct_range[0],
            recipe.swing_pct_range[1],
            recipe.target_lufs,
            recipe.drum_pattern_notes,
            Jsonb(recipe.bass_synth_patch),
            Jsonb(recipe.mixing_chain),
            Jsonb(recipe.arrangement_bars),
            format_pgvector(recipe.embedding),
        )

        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(_UPSERT_RECIPE_SQL, params)
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)
        if row is None:
            raise RuntimeError(f"Failed to upsert genre recipe {recipe.recipe_id}")
        return _row_to_genre_recipe(row)

    async def seed_genre_recipes(self, json_path: Path | None = None) -> list[GenreRecipe]:
        recipes = load_seed_recipes(json_path)
        return [await self.upsert_recipe(recipe) for recipe in recipes]

    async def search_similar_recipes(
        self,
        query_embedding: Sequence[float],
        *,
        genre: TargetGenre | None = None,
        limit: int = 5,
    ) -> list[tuple[GenreRecipe, float]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        vec_literal = format_pgvector(query_embedding)
        if vec_literal is None:
            raise ValueError("query_embedding must be non-empty")

        async def _op(conn: Any) -> list[Any]:
            async with conn.cursor() as cur:
                if genre is not None:
                    await cur.execute(
                        _SEARCH_SIMILAR_BY_GENRE_SQL,
                        (vec_literal, genre, vec_literal, limit),
                    )
                else:
                    await cur.execute(_SEARCH_SIMILAR_ALL_SQL, (vec_literal, vec_literal, limit))
                return list(await cur.fetchall())

        rows = await self._run_with_reconnect(_op)

        results: list[tuple[GenreRecipe, float]] = []
        for row in rows:
            recipe = _row_to_genre_recipe(row)
            similarity = (
                float(row["cosine_similarity"]) if isinstance(row, Mapping) else float(row[13])
            )
            results.append((recipe, similarity))
        return results

    async def log_critic_reward(
        self,
        job_id: UUID,
        verdict: CriticVerdict,
        *,
        recipe_id: UUID | None = None,
        reward_id: UUID | None = None,
    ) -> UUID:
        resolved_reward_id = reward_id or uuid4()
        params = (
            resolved_reward_id,
            job_id,
            recipe_id,
            verdict.dsp_hard_pass,
            Jsonb(verdict.dsp_failures),
            verdict.clap2_anchor_sim,
            verdict.clap2_text_sim,
            verdict.gemini_structure_score,
            verdict.composite_score,
            verdict.accepted,
            verdict.actionable_feedback,
        )

        async def _op(conn: Any) -> Any:
            async with conn.cursor() as cur:
                await cur.execute(_INSERT_CRITIC_REWARD_SQL, params)
                row = await cur.fetchone()
                await conn.commit()
                return row

        row = await self._run_with_reconnect(_op)
        if row is None:
            return resolved_reward_id
        return UUID(str(row["reward_id"] if isinstance(row, Mapping) else row[0]))
