import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  inferCategoryHint,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

interface ModelScopeModelItem {
  Path?: string;
  Name?: string;
  ChineseName?: string;
  License?: string;
  Stars?: number;
  GmtModified?: number;
  Description?: string;
}

/**
 * ModelScope 15-minute cadence poller using `PUT https://modelscope.cn/api/v1/dolphin/models`
 * with `SortBy: "GmtModified"` and `Criterion` filter (NEVER `SingleCriterion`),
 * with 429 exponential backoff.
 */
export async function pollModelScope(options: {
  cursor?: SourceCursorState | null;
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const fetchImpl = options.fetchImpl ?? fetch;

  if (options.cursor?.backoff_until_utc) {
    const backoffMs = Date.parse(options.cursor.backoff_until_utc);
    if (!Number.isNaN(backoffMs) && backoffMs > now.getTime()) {
      return {
        source_name: "modelscope",
        candidates: [],
        changed: false,
        skipped_reason: "modelscope_429_backoff",
        rate_limit_backoff_until_utc: options.cursor.backoff_until_utc,
      };
    }
  }

  // Enforce 15-minute polling cadence
  if (options.cursor?.last_polled_utc) {
    const lastPollMs = Date.parse(options.cursor.last_polled_utc);
    if (!Number.isNaN(lastPollMs) && now.getTime() - lastPollMs < 15 * 60 * 1000) {
      return {
        source_name: "modelscope",
        candidates: [],
        changed: false,
        skipped_reason: "modelscope_15m_cadence_guard",
      };
    }
  }

  const requestBody = {
    PageSize: 20,
    PageNumber: 1,
    SortBy: "GmtModified",
    Target: "",
    Criterion: [
      {
        category: "tasks",
        predicate: "contains",
        values: ["audio", "text-to-music", "audio-generation", "speech-separation"],
      },
    ],
  };

  const res = await safeSourceFetch(
    fetchImpl,
    "https://modelscope.cn/api/v1/dolphin/models",
    {
      method: "PUT",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "User-Agent": RADAR_USER_AGENT,
      },
      body: JSON.stringify(requestBody),
    }
  );

  if (res.status === 429) {
    const prevErrors = Number(options.cursor?.consecutive_errors ?? 0);
    const backoffMinutes = Math.min(240, 15 * 2 ** Math.min(prevErrors, 4));
    const backoffUntilIso = new Date(now.getTime() + backoffMinutes * 60 * 1000).toISOString();
    return {
      source_name: "modelscope",
      candidates: [],
      changed: false,
      skipped_reason: "modelscope_429_backoff",
      rate_limit_backoff_until_utc: backoffUntilIso,
      next_cursor: {
        last_polled_utc: now.toISOString(),
        consecutive_errors: prevErrors + 1,
        backoff_until_utc: backoffUntilIso,
      },
    };
  }

  if (!res.ok) {
    throw new Error(`ModelScope HTTP ${res.status}`);
  }

  const payload = (await res.json()) as {
    Data?: { Model?: { Models?: ModelScopeModelItem[] } };
  };
  const models = payload.Data?.Model?.Models ?? [];
  const cursorEpoch = Number.parseInt(options.cursor?.cursor_value || "0", 10) || 0;
  let maxGmt = cursorEpoch;
  const candidates: CandidateEntity[] = [];

  for (const m of models) {
    const pathPart = String(m.Path || "").trim();
    const namePart = String(m.Name || "").trim();
    if (!pathPart || !namePart) continue;
    const gmt = Number(m.GmtModified ?? 0);
    const gmtSec = gmt > 1e12 ? Math.floor(gmt / 1000) : gmt;
    if (gmtSec > 0 && gmtSec <= cursorEpoch) continue;
    if (gmtSec > maxGmt) maxGmt = gmtSec;

    const repoSlug = `${pathPart}/${namePart}`;
    const url = `https://modelscope.cn/models/${repoSlug}`;
    const desc = String(m.Description || m.ChineseName || "").slice(0, 220);

    candidates.push({
      entity_id: `ms:${repoSlug}`,
      source_name: "modelscope",
      category_hint: inferCategoryHint(`${repoSlug} ${desc}`),
      title: repoSlug,
      org_or_author: pathPart,
      source_url: url,
      repo_url: url,
      published_or_modified_utc:
        gmtSec > 0 ? new Date(gmtSec * 1000).toISOString() : now.toISOString(),
      summary: `ModelScope (${m.License || "unknown"}): ${desc}`,
      likes_or_stars: Number(m.Stars ?? 0),
    });
  }

  return {
    source_name: "modelscope",
    candidates,
    changed: candidates.length > 0,
    next_cursor: {
      cursor_value: String(maxGmt),
      last_polled_utc: now.toISOString(),
      last_success_utc: now.toISOString(),
      consecutive_errors: 0,
      backoff_until_utc: "",
    },
  };
}
