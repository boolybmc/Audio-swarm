import type { DiffEventRow, LeaderboardRow } from "../../src/types";
import type { SourceCursorState } from "../../src/sources";

export interface DailySpendRow {
  day_utc: string;
  spent_usd: number;
  reserved_usd: number;
  hard_cap_usd: number;
  deep_dive_count: number;
  deferred_count: number;
  updated_utc: string;
}

export interface SeenEntityStoreRow {
  entity_id: string;
  source_name: string;
  category_hint: string;
  title: string;
  source_url: string;
  content_sha256: string;
  triage_tier: string;
  is_silent_weight: number;
  is_muted: number;
  first_seen_utc: string;
  last_seen_utc: string;
  last_deep_dive_utc: string;
}

/**
 * Deterministic in-memory Cloudflare D1 mock supporting all 6 hot-plane radar tables,
 * atomic conditional budget reservation, `meta.changes`, `batch()`, and `writeCount` telemetry.
 */
export class MockRadarD1 {
  public sourceCursors = new Map<string, SourceCursorState>();
  public seenEntities = new Map<string, SeenEntityStoreRow>();
  public leaderboardLive = new Map<string, LeaderboardRow>();
  public diffEvents = new Map<string, DiffEventRow>();
  public dailySpend = new Map<string, DailySpendRow>();
  public telegramUpdates = new Map<number, { update_id: number; chat_id: string; received_utc: string }>();
  public producerDirectorConfig = new Map<string, Record<string, unknown>>();
  public writeCount = 0;

  prepare(sql: string): D1PreparedStatement {
    return new MockD1PreparedStatement(this, sql.replace(/\s+/g, " ").trim()) as unknown as D1PreparedStatement;
  }

  async batch<T = unknown>(statements: D1PreparedStatement[]): Promise<D1Result<T>[]> {
    const out: D1Result<T>[] = [];
    for (const stmt of statements) {
      out.push(await stmt.run());
    }
    return out;
  }

  asD1(): D1Database {
    return this as unknown as D1Database;
  }

  executeQuery(sql: string, params: unknown[]): { rows: Record<string, unknown>[]; changes: number } {
    const upper = sql.toUpperCase();

    // --- source_cursors ---
    if (upper.startsWith("SELECT * FROM SOURCE_CURSORS WHERE SOURCE_NAME = ?")) {
      const row = this.sourceCursors.get(String(params[0]));
      return { rows: row ? [{ ...row }] : [], changes: 0 };
    }
    if (upper.startsWith("SELECT COUNT(*) AS CNT FROM SOURCE_CURSORS")) {
      return { rows: [{ cnt: this.sourceCursors.size }], changes: 0 };
    }
    if (upper.startsWith("INSERT OR REPLACE INTO SOURCE_CURSORS")) {
      this.writeCount += 1;
      const row: SourceCursorState = {
        source_name: String(params[0]),
        cursor_value: String(params[1]),
        etag: String(params[2]),
        last_modified: String(params[3]),
        last_polled_utc: String(params[4]),
        last_success_utc: String(params[5]),
        consecutive_errors: Number(params[6]),
        backoff_until_utc: String(params[7]),
        metadata_json: String(params[8]),
      };
      this.sourceCursors.set(row.source_name, row);
      return { rows: [], changes: 1 };
    }

    // --- seen_entities ---
    if (upper.includes("FROM SEEN_ENTITIES WHERE ENTITY_ID = ?")) {
      const row = this.seenEntities.get(String(params[0]));
      return { rows: row ? [{ ...row }] : [], changes: 0 };
    }
    if (upper.startsWith("INSERT OR REPLACE INTO SEEN_ENTITIES")) {
      this.writeCount += 1;
      const entityId = String(params[0]);
      const existing = this.seenEntities.get(entityId);
      const row: SeenEntityStoreRow = {
        entity_id: entityId,
        source_name: String(params[1]),
        category_hint: String(params[2]),
        title: String(params[3]),
        source_url: String(params[4]),
        content_sha256: String(params[5]),
        triage_tier: String(params[6]),
        is_silent_weight: Number(params[7]),
        is_muted: Number(params[8]),
        first_seen_utc: existing?.first_seen_utc ?? String(params[10]),
        last_seen_utc: String(params[11]),
        last_deep_dive_utc: String(params[12]),
      };
      this.seenEntities.set(entityId, row);
      return { rows: [], changes: 1 };
    }
    if (upper.startsWith("UPDATE SEEN_ENTITIES SET LAST_DEEP_DIVE_UTC = ?, LAST_SEEN_UTC = ? WHERE ENTITY_ID = ?")) {
      this.writeCount += 1;
      const row = this.seenEntities.get(String(params[2]));
      if (!row) return { rows: [], changes: 0 };
      row.last_deep_dive_utc = String(params[0]);
      row.last_seen_utc = String(params[1]);
      return { rows: [], changes: 1 };
    }
    if (upper.startsWith("UPDATE SEEN_ENTITIES SET LAST_DEEP_DIVE_UTC = ? WHERE ENTITY_ID = ?")) {
      this.writeCount += 1;
      const row = this.seenEntities.get(String(params[1]));
      if (!row) return { rows: [], changes: 0 };
      row.last_deep_dive_utc = String(params[0]);
      return { rows: [], changes: 1 };
    }
    if (upper.startsWith("UPDATE SEEN_ENTITIES SET IS_MUTED = 1 WHERE ENTITY_ID = ? OR ENTITY_ID LIKE ?")) {
      this.writeCount += 1;
      const exact = String(params[0]);
      const prefix = String(params[1]).replace(/%$/, "");
      let changes = 0;
      for (const row of this.seenEntities.values()) {
        if (row.entity_id === exact || row.entity_id.startsWith(prefix)) {
          row.is_muted = 1;
          changes += 1;
        }
      }
      return { rows: [], changes };
    }

    // --- leaderboard_live ---
    if (upper.startsWith("SELECT COUNT(*) AS CNT FROM LEADERBOARD_LIVE")) {
      return { rows: [{ cnt: this.leaderboardLive.size }], changes: 0 };
    }
    if (upper.startsWith("INSERT OR REPLACE INTO LEADERBOARD_LIVE")) {
      this.writeCount += 1;
      const row: LeaderboardRow = {
        entity_id: String(params[0]),
        category: params[1] as LeaderboardRow["category"],
        rank_current: Number(params[2]),
        rank_prev: Number(params[3]),
        rank_delta: Number(params[4]),
        model_name: String(params[5]),
        org_or_author: String(params[6]),
        source_url: String(params[7]),
        repo_url: String(params[8]),
        license: String(params[9]),
        is_noncommercial: Number(params[10]),
        commercial_allowed: Number(params[11]),
        upgrade_triggered: Number(params[12]),
        is_incumbent: Number(params[13]),
        is_silent_weight: Number(params[14]),
        status_badge: String(params[15]),
        quality_score: Number(params[16]),
        l4_fit_score: Number(params[17]),
        license_score: Number(params[18]),
        velocity_score: Number(params[19]),
        composite_score: Number(params[20]),
        delta_vs_incumbent: Number(params[21]),
        vram_gb: Number(params[22]),
        sample_rate_hz: Number(params[23]),
        dataset_license_notice: String(params[24]),
        summary: String(params[25]),
        updated_utc: String(params[26]),
      };
      this.leaderboardLive.set(row.entity_id, row);
      return { rows: [], changes: 1 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE WHERE CATEGORY = ? AND IS_INCUMBENT = 1")) {
      const cat = String(params[0]);
      const found = Array.from(this.leaderboardLive.values()).find(
        (r) => r.category === cat && r.is_incumbent === 1
      );
      return { rows: found ? [{ ...found }] : [], changes: 0 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE WHERE ENTITY_ID = ? OR ENTITY_ID LIKE ?")) {
      const exact = String(params[0]);
      const prefix = String(params[1]).replace(/%$/, "");
      const found = Array.from(this.leaderboardLive.values()).find(
        (r) => r.entity_id === exact || r.entity_id.startsWith(prefix)
      );
      return { rows: found ? [{ ...found }] : [], changes: 0 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE WHERE CATEGORY = ?")) {
      const cat = String(params[0]);
      const rows = Array.from(this.leaderboardLive.values())
        .filter((r) => r.category === cat)
        .sort((a, b) => a.rank_current - b.rank_current || a.entity_id.localeCompare(b.entity_id))
        .map((r) => ({ ...r }));
      return { rows, changes: 0 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE WHERE LOWER(CATEGORY) LIKE ?")) {
      const needle = String(params[0]).replace(/^%|%$/g, "").toLowerCase();
      const rows = Array.from(this.leaderboardLive.values())
        .filter((r) => r.category.toLowerCase().includes(needle))
        .sort((a, b) => a.rank_current - b.rank_current)
        .slice(0, 10)
        .map((r) => ({ ...r }));
      return { rows, changes: 0 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE WHERE RANK_CURRENT <= 2")) {
      const rows = Array.from(this.leaderboardLive.values())
        .filter((r) => r.rank_current <= 2)
        .sort((a, b) => a.category.localeCompare(b.category) || a.rank_current - b.rank_current)
        .map((r) => ({ ...r }));
      return { rows, changes: 0 };
    }
    if (upper.includes("FROM LEADERBOARD_LIVE")) {
      const rows = Array.from(this.leaderboardLive.values())
        .sort(
          (a, b) =>
            a.category.localeCompare(b.category) ||
            a.rank_current - b.rank_current ||
            a.entity_id.localeCompare(b.entity_id)
        )
        .map((r) => ({ ...r }));
      return { rows, changes: 0 };
    }

    // --- diff_events_5m ---
    if (upper.startsWith("SELECT COUNT(*) AS CNT FROM DIFF_EVENTS_5M")) {
      return { rows: [{ cnt: this.diffEvents.size }], changes: 0 };
    }
    if (upper.startsWith("INSERT OR REPLACE INTO DIFF_EVENTS_5M")) {
      this.writeCount += 1;
      const row: DiffEventRow = {
        event_id: String(params[0]),
        tick_utc: String(params[1]),
        severity: (upper.includes("'S0_SIGNAL'") ? "S0_SIGNAL" : params[2]) as DiffEventRow["severity"],
        category: String(upper.includes("'S0_SIGNAL'") ? params[2] : params[3]),
        entity_id: String(upper.includes("'S0_SIGNAL'") ? params[3] : params[4]),
        model_name: String(upper.includes("'S0_SIGNAL'") ? params[4] : params[5]),
        source_name: String(
          upper.includes("'S0_SIGNAL'")
            ? upper.includes("'MANUAL'")
              ? "manual"
              : upper.includes("'HUGGINGFACE'")
                ? "huggingface"
                : params[5]
            : params[6]
        ),
        summary: String(
          upper.includes("'S0_SIGNAL'")
            ? upper.includes("'MANUAL'") || upper.includes("'HUGGINGFACE'")
              ? params[5]
              : params[6]
            : params[7]
        ),
        delta_json: String(
          upper.includes("'S0_SIGNAL'")
            ? upper.includes("'MANUAL'") || upper.includes("'HUGGINGFACE'")
              ? params[6]
              : params[7]
            : params[8]
        ),
      };
      this.diffEvents.set(row.event_id, row);
      return { rows: [], changes: 1 };
    }
    if (upper.includes("FROM DIFF_EVENTS_5M WHERE SEVERITY = ?")) {
      const sev = String(params[0]);
      const limit = Number(params[1] ?? 40);
      const rows = Array.from(this.diffEvents.values())
        .filter((e) => e.severity === sev)
        .sort((a, b) => b.tick_utc.localeCompare(a.tick_utc))
        .slice(0, limit)
        .map((e) => ({ ...e }));
      return { rows, changes: 0 };
    }
    if (upper.includes("FROM DIFF_EVENTS_5M")) {
      const limit = Number(params[0] ?? 40);
      const rows = Array.from(this.diffEvents.values())
        .sort((a, b) => b.tick_utc.localeCompare(a.tick_utc))
        .slice(0, limit)
        .map((e) => ({ ...e }));
      return { rows, changes: 0 };
    }

    // --- daily_spend_ledger ---
    if (upper.includes("FROM DAILY_SPEND_LEDGER WHERE DAY_UTC = ?")) {
      const row = this.dailySpend.get(String(params[0]));
      return { rows: row ? [{ ...row }] : [], changes: 0 };
    }
    if (upper.startsWith("INSERT OR IGNORE INTO DAILY_SPEND_LEDGER")) {
      const dayUtc = String(params[0]);
      if (this.dailySpend.has(dayUtc)) {
        return { rows: [], changes: 0 };
      }
      this.writeCount += 1;
      this.dailySpend.set(dayUtc, {
        day_utc: dayUtc,
        spent_usd: 0,
        reserved_usd: 0,
        hard_cap_usd: Number(params[1]),
        deep_dive_count: 0,
        deferred_count: 0,
        updated_utc: String(params[2]),
      });
      return { rows: [], changes: 1 };
    }
    if (upper.includes("SET RESERVED_USD = ROUND(RESERVED_USD + ?, 6)")) {
      const est = Number(params[0]);
      const nowIso = String(params[1]);
      const dayUtc = String(params[2]);
      const row = this.dailySpend.get(dayUtc);
      if (!row) return { rows: [], changes: 0 };
      if (Number((row.spent_usd + row.reserved_usd + est).toFixed(6)) <= row.hard_cap_usd) {
        this.writeCount += 1;
        row.reserved_usd = Number((row.reserved_usd + est).toFixed(6));
        row.updated_utc = nowIso;
        return { rows: [], changes: 1 };
      }
      return { rows: [], changes: 0 };
    }
    if (upper.includes("SET DEFERRED_COUNT = DEFERRED_COUNT + 1")) {
      const nowIso = String(params[0]);
      const dayUtc = String(params[1]);
      const row = this.dailySpend.get(dayUtc);
      if (!row) return { rows: [], changes: 0 };
      this.writeCount += 1;
      row.deferred_count += 1;
      row.updated_utc = nowIso;
      return { rows: [], changes: 1 };
    }
    if (upper.includes("SET RESERVED_USD = MAX(0.0, ROUND(RESERVED_USD - ?, 6))")) {
      const reserved = Number(params[0]);
      const actual = Number(params[1]);
      const diveInc = Number(params[2]);
      const nowIso = String(params[3]);
      const dayUtc = String(params[4]);
      const row = this.dailySpend.get(dayUtc);
      if (!row) return { rows: [], changes: 0 };
      this.writeCount += 1;
      row.reserved_usd = Math.max(0, Number((row.reserved_usd - reserved).toFixed(6)));
      row.spent_usd = Number((row.spent_usd + actual).toFixed(6));
      row.deep_dive_count += diveInc;
      row.updated_utc = nowIso;
      return { rows: [], changes: 1 };
    }

    // --- telegram_updates_seen ---
    if (upper.startsWith("INSERT OR IGNORE INTO TELEGRAM_UPDATES_SEEN")) {
      const updateId = Number(params[0]);
      if (this.telegramUpdates.has(updateId)) {
        return { rows: [], changes: 0 };
      }
      this.writeCount += 1;
      this.telegramUpdates.set(updateId, {
        update_id: updateId,
        chat_id: String(params[1]),
        received_utc: String(params[2]),
      });
      return { rows: [], changes: 1 };
    }

    // --- producer_director_config ---
    if (upper.startsWith("SELECT * FROM PRODUCER_DIRECTOR_CONFIG WHERE ID = 'DEFAULT'")) {
      const row = this.producerDirectorConfig.get("default");
      return { rows: row ? [{ ...row }] : [], changes: 0 };
    }
    if (upper.startsWith("INSERT OR REPLACE INTO PRODUCER_DIRECTOR_CONFIG")) {
      this.writeCount += 1;
      const row: Record<string, unknown> = {
        id: String(params[0]),
        enabled: Number(params[1]),
        mode: String(params[2]),
        cadence_hours: Number(params[3]),
        genres_json: String(params[4]),
        favorite_artists_json: String(params[5]),
        custom_artists_json: String(params[6]),
        preferred_engine: String(params[7]),
        target_tracks: Number(params[8]),
        max_attempts: Number(params[9]),
        pass_score_threshold: Number(params[10]),
        session_budget_cap_usd: Number(params[11]),
        daily_budget_cap_usd: Number(params[12]),
        club_humanize_stems: Number(params[13]),
        dj_extended_mix: Number(params[14]),
        rights_attestation_confirmed: Number(params[15]),
        is_private_unreleased: Number(params[16]),
        custom_vibe_note: String(params[17]),
        last_dispatched_utc: String(params[18]),
        last_brief_json: String(params[19]),
        today_utc: String(params[20]),
        today_spent_usd: Number(params[21]),
        total_sessions_dispatched: Number(params[22]),
        updated_utc: String(params[23]),
      };
      this.producerDirectorConfig.set(String(params[0]), row);
      return { rows: [], changes: 1 };
    }

    throw new Error(`MockRadarD1 unhandled SQL: ${sql}`);
  }
}

class MockD1PreparedStatement {
  private params: unknown[] = [];

  constructor(
    private readonly db: MockRadarD1,
    private readonly sql: string
  ) {}

  bind(...values: unknown[]): MockD1PreparedStatement {
    this.params = values;
    return this;
  }

  async first<T = Record<string, unknown>>(): Promise<T | null> {
    const res = this.db.executeQuery(this.sql, this.params);
    return (res.rows[0] as T | undefined) ?? null;
  }

  async all<T = Record<string, unknown>>(): Promise<D1Result<T>> {
    const res = this.db.executeQuery(this.sql, this.params);
    return {
      success: true,
      results: res.rows as T[],
      meta: { changes: res.changes } as D1Result<T>["meta"],
    };
  }

  async run<T = Record<string, unknown>>(): Promise<D1Result<T>> {
    const res = this.db.executeQuery(this.sql, this.params);
    return {
      success: true,
      results: res.rows as T[],
      meta: { changes: res.changes } as D1Result<T>["meta"],
    };
  }
}
