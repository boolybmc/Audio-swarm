import type { CandidateEntity, RadarCategory } from "../types";

export interface SourceCursorState {
  source_name: string;
  cursor_value: string;
  etag: string;
  last_modified: string;
  last_polled_utc: string;
  last_success_utc: string;
  consecutive_errors: number;
  backoff_until_utc: string;
  metadata_json: string;
}

export interface SourcePollResult {
  source_name: CandidateEntity["source_name"];
  candidates: CandidateEntity[];
  changed: boolean;
  skipped_reason?: string;
  next_cursor?: Partial<SourceCursorState>;
  rate_limit_backoff_until_utc?: string;
}

export const RADAR_USER_AGENT =
  "AudioSwarmRadar/1.0 (+https://github.com/boolybmc/Audio-swarm; contact: audio-swarm-radar)";

/**
 * Hard guardrail: NEVER scrape reddit.com directly.
 */
export function assertAllowedSourceUrl(rawUrl: string): string {
  const parsed = new URL(rawUrl);
  const host = parsed.hostname.toLowerCase();
  if (
    host === "reddit.com" ||
    host.endsWith(".reddit.com") ||
    host === "redd.it" ||
    host.endsWith(".redd.it")
  ) {
    throw new Error(`Blocked forbidden direct Reddit scrape URL: ${rawUrl}`);
  }
  return parsed.toString();
}

export async function safeSourceFetch(
  fetchImpl: typeof fetch,
  rawUrl: string,
  init?: RequestInit
): Promise<Response> {
  const safeUrl = assertAllowedSourceUrl(rawUrl);
  return fetchImpl(safeUrl, init);
}

export function inferCategoryHint(text: string): RadarCategory | "" {
  const lower = text.toLowerCase();
  if (
    /\b(roformer|demucs|deformer|stem\s*sep|source\s*separation|vocal\s*sep|dereverb|mvsep)\b/.test(
      lower
    )
  ) {
    return "Stem Sep";
  }
  if (/\b(stemfx|multiafx|matchering|mastering|mixing\s*fx|eq\s*transfer|loudness)\b/.test(lower)) {
    return "Mix / Master";
  }
  if (/\b(clap2|audiobox|aesthetic|beat_this|mir|music\s*critic|audio\s*caption|scaps)\b/.test(lower)) {
    return "MIR / Critic";
  }
  if (/\b(inpaint|lavasr|super-?resolution|vocal\s*restore|audio\s*edit|retake)\b/.test(lower)) {
    return "Inpaint / Edit";
  }
  if (/\b(magenta|realtime|live\s*layer|streaming\s*audio|jam|interactive\s*music)\b/.test(lower)) {
    return "Live / Layer";
  }
  if (/\b(midi|muscriptor|symbolic|abc\s*notation|sheet\s*music|audio-?to-?midi)\b/.test(lower)) {
    return "Symbolic / MIDI";
  }
  if (/\b(ace-?step|yue|diffrhythm|music\s*gen|text-?to-?music|full-?song|lyria)\b/.test(lower)) {
    return "Full-Song Gen";
  }
  return "";
}
