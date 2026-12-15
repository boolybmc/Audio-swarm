"""Deterministic offline unit tests for `packages/hive_mind`."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from packages.contracts import CriticVerdict, GenreRecipe, JobTicket
from packages.hive_mind import (
    AsyncHiveMindStore,
    HiveMindStore,
    LeaseConflictError,
    build_neon_conninfo,
    format_pgvector,
    is_transient_connection_error,
    load_schema_sql,
    load_seed_recipes,
)


class _FakeSyncCursor:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state
        self._last_rows: list[Any] = []

    def execute(self, sql: str, params: Any = None) -> None:
        self._state.executed.append((sql, params))
        self._last_rows = self._state.dispatch(sql, params)

    def fetchone(self) -> Any:
        return self._last_rows[0] if self._last_rows else None

    def fetchall(self) -> list[Any]:
        return list(self._last_rows)

    def __enter__(self) -> _FakeSyncCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeSyncConn:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    def cursor(self) -> _FakeSyncCursor:
        return _FakeSyncCursor(self._state)

    def commit(self) -> None:
        self._state.commits += 1


class _FakeSyncPool:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    @contextmanager
    def connection(self) -> Iterator[_FakeSyncConn]:
        yield _FakeSyncConn(self._state)


class _FakeAsyncCursor:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state
        self._last_rows: list[Any] = []

    async def execute(self, sql: str, params: Any = None) -> None:
        self._state.executed.append((sql, params))
        self._last_rows = self._state.dispatch(sql, params)

    async def fetchone(self) -> Any:
        return self._last_rows[0] if self._last_rows else None

    async def fetchall(self) -> list[Any]:
        return list(self._last_rows)

    async def __aenter__(self) -> _FakeAsyncCursor:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakeAsyncConn:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    def cursor(self) -> _FakeAsyncCursor:
        return _FakeAsyncCursor(self._state)

    async def commit(self) -> None:
        self._state.commits += 1


class _FakeAsyncPool:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    @asynccontextmanager
    async def connection(self) -> Any:
        yield _FakeAsyncConn(self._state)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0


def _parse_vec_str(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    return [float(x) for x in raw.strip("[]").split(",")]


class _FakeDBState:
    """In-memory behavioral simulator for Postgres + pgvector SQL queries."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.commits: int = 0
        self.tickets: dict[UUID, dict[str, Any]] = {}
        self.recipes: dict[UUID, dict[str, Any]] = {}
        self.rewards: list[dict[str, Any]] = []

    def dispatch(self, sql: str, params: Any) -> list[Any]:
        normalized = " ".join(sql.split()).upper()

        if "CREATE TABLE" in normalized:
            return []

        if normalized.startswith("INSERT INTO JOB_TICKETS"):
            (
                job_id,
                track_id,
                status,
                compute_tier,
                lease_owner,
                lease_expires_at,
                retry_count,
                estimated_cost_usd,
                output_artifacts,
            ) = params
            record = {
                "job_id": job_id,
                "track_id": track_id,
                "status": status,
                "compute_tier": compute_tier,
                "lease_owner": lease_owner,
                "lease_expires_at": lease_expires_at,
                "retry_count": retry_count,
                "estimated_cost_usd": estimated_cost_usd,
                "output_artifacts": output_artifacts.obj,
            }
            self.tickets[job_id] = record
            return [record]

        if "SET LEASE_OWNER = %S" in normalized and "UPDATE JOB_TICKETS" in normalized:
            owner, expires_at, job_id, current_time, same_owner = params
            ticket = self.tickets.get(job_id)
            if ticket is None:
                return []
            active_owner = ticket["lease_owner"]
            active_expiry = ticket["lease_expires_at"]
            can_acquire = (
                active_owner is None
                or active_expiry is None
                or active_expiry <= current_time
                or active_owner == same_owner
            )
            if not can_acquire:
                return []
            ticket["lease_owner"] = owner
            ticket["lease_expires_at"] = expires_at
            return [dict(ticket)]

        if "SET LEASE_EXPIRES_AT = %S" in normalized and "UPDATE JOB_TICKETS" in normalized:
            expires_at, job_id, owner, current_time = params
            ticket = self.tickets.get(job_id)
            if ticket is None or ticket["lease_owner"] != owner:
                return []
            active_expiry = ticket["lease_expires_at"]
            if active_expiry is not None and active_expiry <= current_time:
                return []
            ticket["lease_expires_at"] = expires_at
            return [dict(ticket)]

        if "SET LEASE_OWNER = NULL" in normalized and "UPDATE JOB_TICKETS" in normalized:
            job_id, owner = params
            ticket = self.tickets.get(job_id)
            if ticket is None or ticket["lease_owner"] != owner:
                return []
            ticket["lease_owner"] = None
            ticket["lease_expires_at"] = None
            return [(job_id,)]

        if normalized.startswith("INSERT INTO GENRE_RECIPES"):
            (
                recipe_id,
                genre,
                source_url,
                bpm_min,
                bpm_max,
                swing_pct_min,
                swing_pct_max,
                target_lufs,
                drum_pattern_notes,
                bass_synth_patch,
                mixing_chain,
                arrangement_bars,
                embedding,
            ) = params
            record = {
                "recipe_id": recipe_id,
                "genre": genre,
                "source_url": source_url,
                "bpm_min": bpm_min,
                "bpm_max": bpm_max,
                "swing_pct_min": swing_pct_min,
                "swing_pct_max": swing_pct_max,
                "target_lufs": target_lufs,
                "drum_pattern_notes": drum_pattern_notes,
                "bass_synth_patch": bass_synth_patch.obj,
                "mixing_chain": mixing_chain.obj,
                "arrangement_bars": arrangement_bars.obj,
                "embedding": embedding,
            }
            self.recipes[recipe_id] = record
            return [record]

        if "FROM GENRE_RECIPES" in normalized and "COSINE_SIMILARITY" in normalized:
            if "AND GENRE = %S" in normalized:
                vec_str, genre_filter, _, limit = params
            else:
                vec_str, _, limit = params
                genre_filter = None

            query_vec = _parse_vec_str(vec_str)
            assert query_vec is not None
            scored: list[tuple[float, dict[str, Any]]] = []
            for rec in self.recipes.values():
                if rec["embedding"] is None:
                    continue
                if genre_filter is not None and rec["genre"] != genre_filter:
                    continue
                rec_vec = _parse_vec_str(rec["embedding"])
                assert rec_vec is not None
                sim = _cosine_similarity(query_vec, rec_vec)
                row = dict(rec)
                row["cosine_similarity"] = sim
                scored.append((sim, row))
            scored.sort(key=lambda item: item[0], reverse=True)
            return [row for _, row in scored[:limit]]

        if normalized.startswith("INSERT INTO CRITIC_REWARDS"):
            (
                reward_id,
                job_id,
                recipe_id,
                dsp_hard_pass,
                dsp_failures,
                clap2_anchor_sim,
                clap2_text_sim,
                gemini_structure_score,
                composite_score,
                accepted,
                actionable_feedback,
            ) = params
            self.rewards.append(
                {
                    "reward_id": reward_id,
                    "job_id": job_id,
                    "recipe_id": recipe_id,
                    "dsp_hard_pass": dsp_hard_pass,
                    "dsp_failures": dsp_failures.obj,
                    "clap2_anchor_sim": clap2_anchor_sim,
                    "clap2_text_sim": clap2_text_sim,
                    "gemini_structure_score": gemini_structure_score,
                    "composite_score": composite_score,
                    "accepted": accepted,
                    "actionable_feedback": actionable_feedback,
                }
            )
            return [{"reward_id": reward_id}]

        if "FROM CRITIC_REWARDS" in normalized:
            return list(reversed(self.rewards))

        raise AssertionError(f"Unhandled SQL in mock DB: {sql}")


def test_schema_sql_defines_pgvector_and_core_tables() -> None:
    sql = load_schema_sql()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS job_tickets" in sql
    assert "lease_owner TEXT" in sql
    assert "lease_expires_at TIMESTAMPTZ" in sql
    assert "CREATE TABLE IF NOT EXISTS genre_recipes" in sql
    assert "embedding vector" in sql
    assert "CREATE TABLE IF NOT EXISTS critic_rewards" in sql


def test_seed_genre_recipes_from_config_json() -> None:
    recipes = load_seed_recipes()
    assert len(recipes) == 4
    assert {r.genre for r in recipes} == {"uk_garage", "speed_garage", "bassline", "tech_house"}

    state = _FakeDBState()
    store = HiveMindStore(pool=_FakeSyncPool(state))
    store.apply_schema()

    seeded = store.seed_genre_recipes()
    assert len(seeded) == 4
    assert len(state.recipes) == 4
    assert all(isinstance(r, GenreRecipe) for r in seeded)


def test_atomic_lease_acquire_conflict_renew_and_release() -> None:
    state = _FakeDBState()
    store = HiveMindStore(pool=_FakeSyncPool(state))

    job_id = uuid4()
    ticket = JobTicket(
        job_id=job_id,
        track_id=uuid4(),
        status="queued",
        compute_tier="modal_l4",
    )
    store.upsert_job_ticket(ticket)

    t0 = datetime(2026, 12, 13, 22, 0, 0, tzinfo=UTC)

    # Worker A acquires initial lease
    acquired_a = store.acquire_lease(job_id, "worker-a", ttl_seconds=120, now=t0)
    assert acquired_a is not None
    assert acquired_a.lease_owner == "worker-a"
    assert acquired_a.lease_expires_at == t0 + timedelta(seconds=120)

    # Worker B is rejected while Worker A's lease is active
    conflict_b = store.acquire_lease(
        job_id,
        "worker-b",
        ttl_seconds=120,
        now=t0 + timedelta(seconds=30),
    )
    assert conflict_b is None

    with pytest.raises(LeaseConflictError):
        store.acquire_lease(
            job_id,
            "worker-b",
            ttl_seconds=120,
            now=t0 + timedelta(seconds=30),
            raise_on_conflict=True,
        )

    # Worker B cannot renew or release Worker A's lease
    assert (
        store.renew_lease(job_id, "worker-b", ttl_seconds=120, now=t0 + timedelta(seconds=60))
        is None
    )
    assert store.release_lease(job_id, "worker-b") is False

    # Worker A renews its active lease
    renewed_a = store.renew_lease(
        job_id, "worker-a", ttl_seconds=180, now=t0 + timedelta(seconds=60)
    )
    assert renewed_a is not None
    assert renewed_a.lease_expires_at == t0 + timedelta(seconds=240)

    # Once TTL expires, Worker B can atomically take over the lease
    takeover_b = store.acquire_lease(
        job_id,
        "worker-b",
        ttl_seconds=120,
        now=t0 + timedelta(seconds=241),
    )
    assert takeover_b is not None
    assert takeover_b.lease_owner == "worker-b"

    # Worker B releases its lease cleanly
    assert store.release_lease(job_id, "worker-b") is True
    assert state.tickets[job_id]["lease_owner"] is None


def test_recipe_similarity_search_and_reward_logging() -> None:
    state = _FakeDBState()
    store = HiveMindStore(pool=_FakeSyncPool(state))

    seed_recipes = load_seed_recipes()
    ukg = seed_recipes[0].model_copy(update={"embedding": [1.0, 0.0, 0.0]})
    speed = seed_recipes[1].model_copy(update={"embedding": [0.7, 0.7, 0.0]})
    tech = seed_recipes[3].model_copy(update={"embedding": [0.0, 0.0, 1.0]})

    store.upsert_recipe(ukg)
    store.upsert_recipe(speed)
    store.upsert_recipe(tech)

    matches = store.search_similar_recipes([0.95, 0.05, 0.0], limit=2)
    assert len(matches) == 2
    assert matches[0][0].recipe_id == ukg.recipe_id
    assert matches[0][1] > matches[1][1]

    filtered = store.search_similar_recipes([0.95, 0.05, 0.0], genre="tech_house", limit=2)
    assert len(filtered) == 1
    assert filtered[0][0].genre == "tech_house"

    job_id = uuid4()
    verdict = CriticVerdict(
        dsp_hard_pass=True,
        dsp_failures=[],
        clap2_anchor_sim=0.86,
        clap2_text_sim=0.52,
        gemini_structure_score=0.91,
        composite_score=0.84,
        accepted=True,
        actionable_feedback="Tight sub phase and clean 2-step swing.",
    )
    reward_id = store.log_critic_reward(job_id, verdict, recipe_id=ukg.recipe_id)
    assert isinstance(reward_id, UUID)

    recent = store.get_recent_rewards(job_id=job_id, limit=5)
    assert len(recent) == 1
    assert recent[0] == verdict
    assert format_pgvector([0.1, -0.2, 0.3]) == "[0.1,-0.2,0.3]"


@pytest.mark.asyncio
async def test_async_hive_mind_store_lease_and_rewards() -> None:
    state = _FakeDBState()
    store = AsyncHiveMindStore(pool=_FakeAsyncPool(state))
    await store.apply_schema()

    job_id = uuid4()
    await store.upsert_job_ticket(
        JobTicket(
            job_id=job_id,
            track_id=uuid4(),
            status="queued",
            compute_tier="modal_l4",
        )
    )
    t0 = datetime(2026, 12, 13, 22, 15, 0, tzinfo=UTC)
    leased = await store.acquire_lease(job_id, "async-worker-1", ttl_seconds=60, now=t0)
    assert leased is not None
    assert leased.lease_owner == "async-worker-1"

    blocked = await store.acquire_lease(
        job_id, "async-worker-2", ttl_seconds=60, now=t0 + timedelta(seconds=10)
    )
    assert blocked is None

    seeded = await store.seed_genre_recipes()
    assert len(seeded) == 4

    verdict = CriticVerdict(
        dsp_hard_pass=False,
        dsp_failures=["sub_mono_correlation_120hz < 0.85"],
        clap2_anchor_sim=0.71,
        clap2_text_sim=0.45,
        gemini_structure_score=None,
        composite_score=0.49,
        accepted=False,
        actionable_feedback="Mono-sum sub-bass below 130 Hz.",
    )
    reward_id = await store.log_critic_reward(job_id, verdict, recipe_id=seeded[0].recipe_id)
    assert isinstance(reward_id, UUID)
    assert await store.release_lease(job_id, "async-worker-1") is True


def test_neon_store_short_lived_connections_keepalives_and_ssl_drop_recovery() -> None:
    """Verify Neon client uses keepalives/short-lived connections and recovers from SSL drop."""
    conninfo = build_neon_conninfo("postgresql://user:pw@ep-demo.neon.tech/neondb?sslmode=require")
    assert "keepalives=1" in conninfo
    assert "connect_timeout=15" in conninfo
    assert "keepalives_idle=30" in conninfo
    assert "keepalives_interval=10" in conninfo
    assert "keepalives_count=3" in conninfo

    ssl_err = psycopg.OperationalError(
        "consuming input failed: SSL connection has been closed unexpectedly"
    )
    assert is_transient_connection_error(ssl_err) is True
    assert is_transient_connection_error(psycopg.InterfaceError("connection closed")) is True
    assert is_transient_connection_error(ValueError("bad input")) is False

    state = _FakeDBState()
    connect_calls: list[str] = []
    closed_count = 0

    class _FlakySyncCursor(_FakeSyncCursor):
        def __init__(self, st: _FakeDBState, *, fail_ssl: bool) -> None:
            super().__init__(st)
            self._fail_ssl = fail_ssl

        def execute(self, sql: str, params: Any = None) -> None:
            if self._fail_ssl:
                raise psycopg.OperationalError(
                    "consuming input failed: SSL connection has been closed unexpectedly"
                )
            super().execute(sql, params)

    class _ShortLivedSyncConn:
        def __init__(
            self,
            st: _FakeDBState,
            *,
            fail_ssl: bool = False,
            closed: bool = False,
        ) -> None:
            self._state = st
            self._fail_ssl = fail_ssl
            self.closed = closed

        def cursor(self) -> _FlakySyncCursor:
            return _FlakySyncCursor(self._state, fail_ssl=self._fail_ssl)

        def commit(self) -> None:
            self._state.commits += 1

        def close(self) -> None:
            nonlocal closed_count
            self.closed = True
            closed_count += 1

    # Attempt 1 fails with Neon idle SSL drop; attempt 2 opens fresh connection and succeeds.
    # Attempt 3 returns a pre-closed connection; attempt 4 opens fresh connection and succeeds.
    plan = [
        {"fail_ssl": True, "closed": False},
        {"fail_ssl": False, "closed": False},
        {"fail_ssl": False, "closed": True},
        {"fail_ssl": False, "closed": False},
    ]

    def _connect_fn(dsn_str: str) -> _ShortLivedSyncConn:
        idx = len(connect_calls)
        connect_calls.append(dsn_str)
        cfg = plan[idx]
        return _ShortLivedSyncConn(state, fail_ssl=cfg["fail_ssl"], closed=cfg["closed"])

    store = HiveMindStore(
        dsn="postgresql://user:pw@ep-demo.neon.tech/neondb?sslmode=require",
        connect_fn=_connect_fn,
    )
    job_id = uuid4()
    ticket = JobTicket(
        job_id=job_id,
        track_id=uuid4(),
        status="mastering",
        compute_tier="modal_l4",
    )

    saved = store.upsert_job_ticket(ticket)
    assert saved.job_id == job_id
    assert saved.status == "mastering"
    assert len(connect_calls) == 2
    assert closed_count == 2  # every short-lived connection closed immediately after op
    assert all("keepalives=1" in c for c in connect_calls)

    # Next op encounters a pre-closed socket and cleanly reconnects
    updated = store.upsert_job_ticket(ticket.model_copy(update={"status": "completed"}))
    assert updated.status == "completed"
    assert len(connect_calls) == 4
    assert closed_count == 4


@pytest.mark.asyncio
async def test_async_neon_store_recovers_from_ssl_drop() -> None:
    state = _FakeDBState()
    connect_calls = 0
    closed_calls = 0

    class _FlakyAsyncCursor(_FakeAsyncCursor):
        def __init__(self, st: _FakeDBState, *, fail_ssl: bool) -> None:
            super().__init__(st)
            self._fail_ssl = fail_ssl

        async def execute(self, sql: str, params: Any = None) -> None:
            if self._fail_ssl:
                raise psycopg.OperationalError(
                    "consuming input failed: SSL connection has been closed unexpectedly"
                )
            await super().execute(sql, params)

    class _ShortLivedAsyncConn:
        def __init__(self, st: _FakeDBState, *, fail_ssl: bool) -> None:
            self._state = st
            self._fail_ssl = fail_ssl
            self.closed = False

        def cursor(self) -> _FlakyAsyncCursor:
            return _FlakyAsyncCursor(self._state, fail_ssl=self._fail_ssl)

        async def commit(self) -> None:
            self._state.commits += 1

        async def close(self) -> None:
            nonlocal closed_calls
            self.closed = True
            closed_calls += 1

    async def _async_connect(_dsn: str) -> _ShortLivedAsyncConn:
        nonlocal connect_calls
        connect_calls += 1
        return _ShortLivedAsyncConn(state, fail_ssl=(connect_calls == 1))

    store = AsyncHiveMindStore(
        dsn="postgresql://user:pw@ep-demo.neon.tech/neondb?sslmode=require",
        connect_fn=_async_connect,
    )
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=uuid4(),
        status="tagging",
        compute_tier="modal_l4",
    )
    saved = await store.upsert_job_ticket(ticket)
    assert saved.status == "tagging"
    assert connect_calls == 2
    assert closed_calls == 2
