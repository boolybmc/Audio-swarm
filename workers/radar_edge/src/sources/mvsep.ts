import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

interface MvsepLeaderboardItem {
  id?: string | number;
  model_name?: string;
  name?: string;
  category?: string;
  sdr?: number;
  score?: number;
  url?: string;
  updated_at?: string;
}

/**
 * Polite 15-minute conditional poller on:
 * - `https://mvsep.com/api/quality_checker/leaderboard`
 * - `https://mvsep.com/quality_checker/queue`
 */
export async function pollMvsep(options: {
  cursor?: SourceCursorState | null;
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const fetchImpl = options.fetchImpl ?? fetch;

  if (options.cursor?.last_polled_utc) {
    const lastMs = Date.parse(options.cursor.last_polled_utc);
    if (!Number.isNaN(lastMs) && now.getTime() - lastMs < 15 * 60 * 1000) {
      return {
        source_name: "mvsep",
        candidates: [],
        changed: false,
        skipped_reason: "mvsep_15m_cadence_guard",
      };
    }
  }

  const headers: Record<string, string> = {
    Accept: "application/json, text/html;q=0.8",
    "User-Agent": RADAR_USER_AGENT,
  };
  if (options.cursor?.etag) {
    headers["If-None-Match"] = options.cursor.etag;
  }
  if (options.cursor?.last_modified) {
    headers["If-Modified-Since"] = options.cursor.last_modified;
  }

  const lbRes = await safeSourceFetch(
    fetchImpl,
    "https://mvsep.com/api/quality_checker/leaderboard",
    { method: "GET", headers }
  );

  if (lbRes.status === 304) {
    return {
      source_name: "mvsep",
      candidates: [],
      changed: false,
      skipped_reason: "mvsep_304_not_modified",
    };
  }

  const candidates: CandidateEntity[] = [];
  let nextEtag = lbRes.headers.get("etag") || options.cursor?.etag || "";
  let nextLastMod = lbRes.headers.get("last-modified") || options.cursor?.last_modified || "";

  if (lbRes.ok) {
    const data = (await lbRes.json()) as
      | MvsepLeaderboardItem[]
      | { results?: MvsepLeaderboardItem[]; items?: MvsepLeaderboardItem[] };
    const rows = Array.isArray(data) ? data : (data.results ?? data.items ?? []);
    for (const row of rows.slice(0, 15)) {
      const name = String(row.model_name || row.name || "").trim();
      if (!name) continue;
      const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      const sdr = row.sdr ?? row.score;
      candidates.push({
        entity_id: `mvsep:${slug}`,
        source_name: "mvsep",
        category_hint: "Stem Sep",
        title: `MVSEP: ${name}`,
        org_or_author: "MVSEP",
        source_url: row.url || "https://mvsep.com/quality_checker/leaderboard",
        repo_url: row.url || "",
        published_or_modified_utc: row.updated_at || now.toISOString(),
        summary: `MVSEP stem benchmark (${row.category || "multi-stem"}): SDR=${sdr ?? "n/a"}`,
      });
    }
  }

  // Polite conditional check on queue page for newly queued silent checkpoints
  const queueRes = await safeSourceFetch(fetchImpl, "https://mvsep.com/quality_checker/queue", {
    method: "GET",
    headers,
  });
  if (queueRes.ok) {
    const queueText = await queueRes.text();
    const mentions = queueText.match(/(?:subroformer|roformer|deformer|bs[_-]?roformer)[\w.-]*/gi) ?? [];
    for (const token of Array.from(new Set(mentions)).slice(0, 5)) {
      const slug = token.toLowerCase().replace(/[^a-z0-9]+/g, "-");
      candidates.push({
        entity_id: `mvsep-queue:${slug}`,
        source_name: "mvsep",
        category_hint: "Stem Sep",
        title: `MVSEP Queue: ${token}`,
        org_or_author: "MVSEP Queue",
        source_url: "https://mvsep.com/quality_checker/queue",
        published_or_modified_utc: now.toISOString(),
        summary: `Observed in MVSEP quality_checker queue: ${token}`,
      });
    }
  }

  return {
    source_name: "mvsep",
    candidates,
    changed: candidates.length > 0,
    next_cursor: {
      cursor_value: now.toISOString(),
      etag: nextEtag,
      last_modified: nextLastMod,
      last_polled_utc: now.toISOString(),
      last_success_utc: now.toISOString(),
    },
  };
}
