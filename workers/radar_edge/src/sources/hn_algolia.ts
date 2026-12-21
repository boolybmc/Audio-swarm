import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  inferCategoryHint,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

interface HnHit {
  objectID?: string;
  title?: string;
  url?: string;
  author?: string;
  points?: number;
  created_at_i?: number;
  created_at?: string;
}

const HN_AUDIO_QUERY =
  "audio model OR stem separation OR roformer OR music generation OR midi OR clap2 OR mastering";

/**
 * Polls HN Algolia `search_by_date` with `numericFilters=created_at_i><last_cursor>`.
 */
export async function pollHnAlgolia(options: {
  cursor?: SourceCursorState | null;
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const fetchImpl = options.fetchImpl ?? fetch;
  const fallbackCursor = Math.floor((now.getTime() - 60 * 60 * 1000) / 1000);
  const parsedCursor = Number.parseInt(options.cursor?.cursor_value || "", 10);
  const lastCursorEpoch = Number.isFinite(parsedCursor) && parsedCursor > 0 ? parsedCursor : fallbackCursor;

  const url = new URL("https://hn.algolia.com/api/v1/search_by_date");
  url.searchParams.set("query", HN_AUDIO_QUERY);
  url.searchParams.set("tags", "story");
  url.searchParams.set("numericFilters", `created_at_i>${lastCursorEpoch}`);
  url.searchParams.set("hitsPerPage", "20");

  const res = await safeSourceFetch(fetchImpl, url.toString(), {
    method: "GET",
    headers: { Accept: "application/json", "User-Agent": RADAR_USER_AGENT },
  });
  if (!res.ok) {
    throw new Error(`HN Algolia HTTP ${res.status}`);
  }

  const data = (await res.json()) as { hits?: HnHit[] };
  const hits = Array.isArray(data.hits) ? data.hits : [];
  let maxCreatedI = lastCursorEpoch;
  const candidates: CandidateEntity[] = [];

  for (const hit of hits) {
    const objectId = String(hit.objectID || "").trim();
    const title = String(hit.title || "").trim();
    const createdI = Number(hit.created_at_i ?? 0);
    if (!objectId || !title) continue;
    if (createdI > maxCreatedI) maxCreatedI = createdI;

    const targetUrl = String(
      hit.url || `https://news.ycombinator.com/item?id=${objectId}`
    ).trim();
    const hint = inferCategoryHint(`${title} ${targetUrl}`);
    if (!hint && !/\b(audio|music|vocal|stem|synth|midi|speech|acoustics)\b/i.test(title)) {
      continue;
    }

    candidates.push({
      entity_id: `hn:${objectId}`,
      source_name: "hn_algolia",
      category_hint: hint,
      title,
      org_or_author: String(hit.author || "hn"),
      source_url: targetUrl,
      repo_url: targetUrl.includes("github.com") || targetUrl.includes("huggingface.co") ? targetUrl : "",
      published_or_modified_utc: hit.created_at || new Date(createdI * 1000).toISOString(),
      summary: `HN (${Number(hit.points ?? 0)} pts): ${title}`,
      likes_or_stars: Number(hit.points ?? 0),
    });
  }

  return {
    source_name: "hn_algolia",
    candidates,
    changed: candidates.length > 0 || maxCreatedI > lastCursorEpoch,
    next_cursor: {
      cursor_value: String(maxCreatedI),
      last_polled_utc: now.toISOString(),
      last_success_utc: now.toISOString(),
    },
  };
}
