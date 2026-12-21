import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  inferCategoryHint,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

export const WATCHED_GITHUB_REPOS = [
  "ace-step/ACE-Step-1.5",
  "archimickey/SubRoformer",
  "barry-mir/stemfx",
  "ysharma3501/LavaSR",
  "nomadkaraoke/python-audio-separator",
  "facebookresearch/audiobox-aesthetics",
  "LAION-AI/CLAP",
] as const;

interface GitHubRepoMetadataCursor {
  repos?: Record<string, { etag?: string; last_modified?: string; latest_tag?: string }>;
  last_search_utc?: string;
}

interface GitHubReleaseItem {
  id?: number;
  tag_name?: string;
  name?: string;
  html_url?: string;
  published_at?: string;
  body?: string;
}

interface GitHubSearchRepoItem {
  full_name?: string;
  html_url?: string;
  description?: string;
  stargazers_count?: number;
  pushed_at?: string;
  owner?: { login?: string };
}

function parseMeta(raw?: string): GitHubRepoMetadataCursor {
  if (!raw) return {};
  try {
    return JSON.parse(raw) as GitHubRepoMetadataCursor;
  } catch {
    return {};
  }
}

export function shouldRunGitHubSearchDiscovery(
  lastSearchUtc: string | undefined,
  now: Date
): boolean {
  if (!lastSearchUtc) return true;
  const prevMs = Date.parse(lastSearchUtc);
  if (Number.isNaN(prevMs)) return true;
  return now.getTime() - prevMs >= 15 * 60 * 1000;
}

/**
 * Ban-proof GitHub conditional REST poller:
 * - Sends BOTH `If-None-Match` and `If-Modified-Since` headers; `304 Not Modified` = zero-delta/zero-write.
 * - Polls watched repos sequentially (no burst fan-out).
 * - Respects `x-ratelimit-reset` backoff.
 * - Runs GitHub Search discovery at most once every 15 minutes.
 */
export async function pollGitHub(options: {
  githubToken?: string;
  cursor?: SourceCursorState | null;
  repos?: readonly string[];
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const fetchImpl = options.fetchImpl ?? fetch;
  const repos = options.repos ?? WATCHED_GITHUB_REPOS;
  const meta = parseMeta(options.cursor?.metadata_json);
  const repoState: Record<string, { etag?: string; last_modified?: string; latest_tag?: string }> = {
    ...(meta.repos ?? {}),
  };

  if (options.cursor?.backoff_until_utc) {
    const backoffMs = Date.parse(options.cursor.backoff_until_utc);
    if (!Number.isNaN(backoffMs) && backoffMs > now.getTime()) {
      return {
        source_name: "github",
        candidates: [],
        changed: false,
        skipped_reason: "github_rate_limit_backoff",
        rate_limit_backoff_until_utc: options.cursor.backoff_until_utc,
      };
    }
  }

  const baseHeaders: Record<string, string> = {
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": RADAR_USER_AGENT,
  };
  if (options.githubToken && options.githubToken.trim()) {
    baseHeaders.Authorization = `Bearer ${options.githubToken.trim()}`;
  }

  const candidates: CandidateEntity[] = [];
  let anyMetadataChanged = false;
  let rateLimitBackoffIso: string | undefined;

  // Sequential polling to avoid burst throttling
  for (const repo of repos) {
    const prev = repoState[repo] ?? {};
    const reqHeaders: Record<string, string> = { ...baseHeaders };
    // Send BOTH If-None-Match and If-Modified-Since when available
    if (prev.etag) {
      reqHeaders["If-None-Match"] = prev.etag;
    }
    if (prev.last_modified) {
      reqHeaders["If-Modified-Since"] = prev.last_modified;
    } else if (options.cursor?.last_modified) {
      reqHeaders["If-Modified-Since"] = options.cursor.last_modified;
    }

    const res = await safeSourceFetch(
      fetchImpl,
      `https://api.github.com/repos/${repo}/releases?per_page=3`,
      { method: "GET", headers: reqHeaders }
    );

    const remainingHeader = res.headers.get("x-ratelimit-remaining");
    const resetHeader = res.headers.get("x-ratelimit-reset");
    if (
      res.status === 403 ||
      res.status === 429 ||
      (remainingHeader !== null && Number(remainingHeader) <= 2)
    ) {
      const resetSec = Number(resetHeader || 0);
      const backoffMs =
        resetSec > 0 ? resetSec * 1000 + 5_000 : now.getTime() + 15 * 60 * 1000;
      rateLimitBackoffIso = new Date(backoffMs).toISOString();
      break;
    }

    if (res.status === 304) {
      // Strictly zero-delta, zero-write
      continue;
    }
    if (!res.ok) {
      continue;
    }

    const nextEtag = res.headers.get("etag") || prev.etag || "";
    const nextLastMod = res.headers.get("last-modified") || prev.last_modified || "";
    const releases = (await res.json()) as GitHubReleaseItem[];
    const latest = Array.isArray(releases) ? releases[0] : undefined;

    if (latest && latest.tag_name && latest.tag_name !== prev.latest_tag) {
      anyMetadataChanged = true;
      repoState[repo] = {
        etag: nextEtag,
        last_modified: nextLastMod,
        latest_tag: latest.tag_name,
      };
      const author = repo.split("/")[0] || "";
      candidates.push({
        entity_id: `gh:${repo}@${latest.tag_name}`,
        source_name: "github",
        category_hint: inferCategoryHint(`${repo} ${latest.name || ""} ${latest.body || ""}`),
        title: `${repo} ${latest.tag_name}`,
        org_or_author: author,
        source_url: latest.html_url || `https://github.com/${repo}/releases`,
        repo_url: `https://github.com/${repo}`,
        published_or_modified_utc: latest.published_at || now.toISOString(),
        summary: `${latest.name || latest.tag_name}: ${String(latest.body || "").slice(0, 220)}`,
      });
    } else if (nextEtag !== prev.etag || nextLastMod !== prev.last_modified) {
      anyMetadataChanged = true;
      repoState[repo] = {
        etag: nextEtag,
        last_modified: nextLastMod,
        latest_tag: prev.latest_tag,
      };
    }
  }

  let nextSearchUtc = meta.last_search_utc;
  if (!rateLimitBackoffIso && shouldRunGitHubSearchDiscovery(meta.last_search_utc, now)) {
    const sinceDate = new Date(now.getTime() - 48 * 60 * 60 * 1000).toISOString().slice(0, 10);
    const searchUrl = new URL("https://api.github.com/search/repositories");
    searchUrl.searchParams.set(
      "q",
      `(roformer OR stem-separation OR music-generation OR audiobox OR clap2) pushed:>=${sinceDate}`
    );
    searchUrl.searchParams.set("sort", "updated");
    searchUrl.searchParams.set("per_page", "10");

    const searchRes = await safeSourceFetch(fetchImpl, searchUrl.toString(), {
      method: "GET",
      headers: baseHeaders,
    });
    if (searchRes.status === 403 || searchRes.status === 429) {
      const resetSec = Number(searchRes.headers.get("x-ratelimit-reset") || 0);
      const backoffMs =
        resetSec > 0 ? resetSec * 1000 + 5_000 : now.getTime() + 15 * 60 * 1000;
      rateLimitBackoffIso = new Date(backoffMs).toISOString();
    } else if (searchRes.ok) {
      nextSearchUtc = now.toISOString();
      anyMetadataChanged = true;
      const body = (await searchRes.json()) as { items?: GitHubSearchRepoItem[] };
      for (const item of body.items ?? []) {
        const fullName = String(item.full_name || "").trim();
        if (!fullName) continue;
        candidates.push({
          entity_id: `gh:${fullName}`,
          source_name: "github",
          category_hint: inferCategoryHint(`${fullName} ${item.description || ""}`),
          title: fullName,
          org_or_author: String(item.owner?.login || fullName.split("/")[0] || ""),
          source_url: item.html_url || `https://github.com/${fullName}`,
          repo_url: item.html_url || `https://github.com/${fullName}`,
          published_or_modified_utc: item.pushed_at || now.toISOString(),
          summary: String(item.description || "Audio AI repository update").slice(0, 240),
          likes_or_stars: Number(item.stargazers_count ?? 0),
        });
      }
    }
  }

  const changed = candidates.length > 0 || anyMetadataChanged;
  return {
    source_name: "github",
    candidates,
    changed,
    rate_limit_backoff_until_utc: rateLimitBackoffIso,
    next_cursor: changed || rateLimitBackoffIso
      ? {
          cursor_value: now.toISOString(),
          last_polled_utc: now.toISOString(),
          last_success_utc: rateLimitBackoffIso
            ? options.cursor?.last_success_utc || ""
            : now.toISOString(),
          backoff_until_utc: rateLimitBackoffIso || "",
          metadata_json: JSON.stringify({
            repos: repoState,
            last_search_utc: nextSearchUtc,
          }),
        }
      : undefined,
  };
}
