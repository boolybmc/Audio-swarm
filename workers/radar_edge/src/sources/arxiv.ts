import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  inferCategoryHint,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

const ARXIV_MIN_SPACING_MS = 3100;
const CODE_LINK_RE = /https?:\/\/(?:www\.)?(?:github\.com|huggingface\.co)\/[^\s<>"')]+/gi;

/**
 * Checks whether `date` falls inside the arXiv daily announcement window:
 * 19:55–21:00 US Eastern (`America/New_York`), Sunday through Thursday only.
 */
export function isWithinArxivWindow(date: Date): boolean {
  const formatter = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York",
    weekday: "short",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const parts = formatter.formatToParts(date);
  const weekday = parts.find((p) => p.type === "weekday")?.value || "";
  const hour = Number.parseInt(parts.find((p) => p.type === "hour")?.value || "0", 10);
  const minute = Number.parseInt(parts.find((p) => p.type === "minute")?.value || "0", 10);

  const allowedDays = new Set(["Sun", "Mon", "Tue", "Wed", "Thu"]);
  if (!allowedDays.has(weekday)) {
    return false;
  }

  const totalMinutes = hour * 60 + minute;
  const startMinutes = 19 * 60 + 55; // 19:55 ET
  const endMinutes = 21 * 60; // 21:00 ET
  return totalMinutes >= startMinutes && totalMinutes <= endMinutes;
}

function extractTagValue(block: string, tag: string): string {
  const match = new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, "i").exec(block);
  return match && match[1] ? match[1].replace(/\s+/g, " ").trim() : "";
}

/**
 * Adaptive cadence arXiv poller:
 * - Polls `export.arxiv.org/api/query` (`cat:cs.SD OR cat:eess.AS`) ONLY during
 *   `19:55–21:00 US Eastern (Sun–Thu)`.
 * - Enforces `>= 3.1s` spacing, single connection, and descriptive `User-Agent`.
 * - Requires at least one `github.com` or `huggingface.co` link in the entry.
 */
export async function pollArxiv(options: {
  cursor?: SourceCursorState | null;
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const fetchImpl = options.fetchImpl ?? fetch;

  if (!isWithinArxivWindow(now)) {
    return {
      source_name: "arxiv",
      candidates: [],
      changed: false,
      skipped_reason: "outside_arxiv_eastern_window",
    };
  }

  if (options.cursor?.last_polled_utc) {
    const elapsedMs = now.getTime() - Date.parse(options.cursor.last_polled_utc);
    if (!Number.isNaN(elapsedMs) && elapsedMs < ARXIV_MIN_SPACING_MS) {
      return {
        source_name: "arxiv",
        candidates: [],
        changed: false,
        skipped_reason: "arxiv_min_spacing_3100ms",
      };
    }
  }

  const url = new URL("https://export.arxiv.org/api/query");
  url.searchParams.set("search_query", "cat:cs.SD OR cat:eess.AS");
  url.searchParams.set("sortBy", "submittedDate");
  url.searchParams.set("sortOrder", "descending");
  url.searchParams.set("max_results", "20");

  const res = await safeSourceFetch(fetchImpl, url.toString(), {
    method: "GET",
    headers: {
      Accept: "application/atom+xml",
      "User-Agent": RADAR_USER_AGENT,
    },
  });
  if (!res.ok) {
    throw new Error(`arXiv API HTTP ${res.status}`);
  }

  const xml = await res.text();
  const entryRegex = /<entry>([\s\S]*?)<\/entry>/gi;
  const cursorIso = options.cursor?.cursor_value || "";
  const cursorMs = cursorIso ? Date.parse(cursorIso) : Number.NaN;
  let maxPublishedIso = cursorIso;
  const candidates: CandidateEntity[] = [];

  let match: RegExpExecArray | null = entryRegex.exec(xml);
  while (match !== null) {
    const block = match[1] || "";
    const rawId = extractTagValue(block, "id");
    const title = extractTagValue(block, "title");
    const summary = extractTagValue(block, "summary");
    const published = extractTagValue(block, "published") || now.toISOString();
    const author = extractTagValue(block, "name") || "arXiv";

    const links = `${summary} ${block}`.match(CODE_LINK_RE) ?? [];
    const repoUrl = links[0]?.replace(/[.,;)]+$/, "") || "";

    const pubMs = Date.parse(published);
    if (repoUrl && rawId && title && (Number.isNaN(cursorMs) || Number.isNaN(pubMs) || pubMs > cursorMs)) {
      if (!Number.isNaN(pubMs) && (!maxPublishedIso || pubMs > Date.parse(maxPublishedIso))) {
        maxPublishedIso = new Date(pubMs).toISOString();
      }
      const shortId = rawId.split("/abs/")[1]?.replace(/v\d+$/, "") || rawId;
      candidates.push({
        entity_id: `arxiv:${shortId}`,
        source_name: "arxiv",
        category_hint: inferCategoryHint(`${title} ${summary}`),
        title,
        org_or_author: author,
        source_url: rawId,
        repo_url: repoUrl,
        published_or_modified_utc: published,
        summary: `${summary.slice(0, 220)} | code: ${repoUrl}`,
      });
    }

    match = entryRegex.exec(xml);
  }

  return {
    source_name: "arxiv",
    candidates,
    changed: candidates.length > 0,
    next_cursor: {
      cursor_value: maxPublishedIso || now.toISOString(),
      last_polled_utc: now.toISOString(),
      last_success_utc: now.toISOString(),
    },
  };
}
