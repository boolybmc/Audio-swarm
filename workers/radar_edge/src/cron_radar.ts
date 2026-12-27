import { sha256Hex } from "./auth_guard";
import {
  GEMINI_API_REVISION,
  GEMINI_INTERACTIONS_API_URL,
  GEMINI_TRIAGE_MODEL,
  extractTextFromInteractionSteps,
  type GeminiInteractionResponse,
} from "./gemini_rubric";
import {
  inferCategoryHint,
  pollArxiv,
  pollGitHub,
  pollHnAlgolia,
  pollHuggingFace,
  pollModelScope,
  pollMvsep,
  type SourceCursorState,
  type SourcePollResult,
} from "./sources";
import {
  RADAR_CATEGORIES,
  TriageTierSchema,
  type CandidateEntity,
  type RadarCategory,
  type RadarEnv,
  type TriageDecision,
} from "./types";

const DEFAULT_COOLDOWN_DAYS = 7;

interface SeenEntityRow {
  entity_id: string;
  content_sha256: string;
  is_muted: number;
  last_deep_dive_utc: string;
}

export interface CronTickSummary {
  tick_utc: string;
  sources_polled: string[];
  sources_errored: Array<{ source: string; error: string }>;
  new_candidates: number;
  s0_diffs_written: number;
  workflows_triggered: string[];
  zero_delta_tick: boolean;
}

export function computeJitteredBackoffIso(consecutiveErrors: number, now: Date): string {
  const baseMinutes = Math.min(180, 5 * 2 ** Math.min(consecutiveErrors, 5));
  // Deterministic bounded jitter derived from timestamp + error count (no Math.random for security hygiene)
  const jitterSec = ((now.getUTCMinutes() * 37 + consecutiveErrors * 19) % 45) + 5;
  return new Date(now.getTime() + baseMinutes * 60 * 1000 + jitterSec * 1000).toISOString();
}

export async function computeCandidateContentHash(candidate: CandidateEntity): Promise<string> {
  const canonical = JSON.stringify({
    entity_id: candidate.entity_id,
    title: candidate.title,
    source_url: candidate.source_url,
    repo_url: candidate.repo_url || "",
    summary: candidate.summary,
    weight_files: [...(candidate.weight_files ?? [])].sort(),
  });
  return sha256Hex(canonical);
}

export function isWithinCooldown(
  lastDeepDiveUtc: string | null | undefined,
  cooldownDays: number,
  now: Date
): boolean {
  if (!lastDeepDiveUtc) return false;
  const prevMs = Date.parse(lastDeepDiveUtc);
  if (Number.isNaN(prevMs)) return false;
  return now.getTime() - prevMs < cooldownDays * 24 * 60 * 60 * 1000;
}

const SPEECH_ONLY_NOISE_RE =
  /(^|[^a-z0-9])(piper|speecht5|whisper|kokoro|vits|xtts|f5-?tts|cosyvoice|parakeet|orpheus|chatterbox|mms-?tts|text-to-speech|automatic-speech-recognition|voice-activity-detection|speaker-diarization|tts|asr|stt)([^a-z0-9]|$)/i;
const MUSIC_PRODUCTION_RE =
  /(subroformer|deformer|stemfx|lavasr|clap2|audiobox|ace-?step|acemusic|magenta\s*rt3|muscriptor|yue2|sheetsage|roformer|demucs|stem|mastering|mixing|music|song|midi|inpaint|source-separation|accompaniment|bpm|synth|drum|dj)/i;

function heuristicTriage(candidates: CandidateEntity[]): TriageDecision[] {
  return candidates.map((c) => {
    const text = `${c.title} ${c.summary}`.toLowerCase();
    const category: RadarCategory =
      c.category_hint || inferCategoryHint(text) || RADAR_CATEGORIES[0];

    const hasMusicSignal = MUSIC_PRODUCTION_RE.test(text);
    if (SPEECH_ONLY_NOISE_RE.test(text) && !hasMusicSignal) {
      return {
        entity_id: c.entity_id,
        tier: "NOISE",
        category,
        reason: "Speech-only TTS/ASR checkpoint excluded from Audio-swarm music radar.",
      };
    }

    if (
      (c.is_silent_weight && hasMusicSignal) ||
      /\b(subroformer|deformer|stemfx|lavasr|clap2|audiobox|ace-?step|acemusic|magenta\s*rt3|muscriptor|yue2|sheetsage2)\b/.test(
        text
      )
    ) {
      return {
        entity_id: c.entity_id,
        tier: c.is_silent_weight ? "P0_BREAKTHROUGH" : "P1_NOTABLE",
        category,
        reason: c.is_silent_weight
          ? "Music silent-weight checkpoint release (.safetensors/.ckpt/.gguf, <50 likes)."
          : "Matches tracked Audio-swarm SOTA audio model family.",
      };
    }

    if (c.is_silent_weight || /\b(roformer|demucs|stem|mastering|music|midi|inpaint)\b/.test(text)) {
      return {
        entity_id: c.entity_id,
        tier: "P2_WATCHLIST",
        category,
        reason: "Unverified audio ML update queued for watchlist / Antigravity review.",
      };
    }

    return {
      entity_id: c.entity_id,
      tier: "NOISE",
      category,
      reason: "Low signal relevance to Audio-swarm production stack.",
    };
  });
}

/**
 * Tier 1 free batch triage using `gemini-3.5-flash-lite` (`P0_BREAKTHROUGH | P1_NOTABLE | P2_WATCHLIST | NOISE`),
 * with clean deterministic heuristic fallback when offline or key is absent.
 */
export async function triageCandidatesWithFlashLite(
  candidates: CandidateEntity[],
  options: { geminiApiKey?: string; fetchImpl?: typeof fetch }
): Promise<TriageDecision[]> {
  if (candidates.length === 0) return [];
  const apiKey = (options.geminiApiKey || "").trim();
  if (!apiKey) {
    return heuristicTriage(candidates);
  }

  const fetchImpl = options.fetchImpl ?? fetch;
  const prompt =
    "Classify each music/audio AI release candidate for Audio-swarm (7 categories: " +
    RADAR_CATEGORIES.join(", ") +
    "). Classify speech-only TTS, ASR, Whisper, Piper, SpeechT5, Kokoro, or voice-cloning checkpoints as NOISE. " +
    "Tiers: P0_BREAKTHROUGH (major music silent weight release or SOTA 48kHz music model), " +
    "P1_NOTABLE (meaningful music/stem/mastering/MIR/MIDI model worth deep audit), P2_WATCHLIST (minor update/paper), NOISE. " +
    "Return JSON array of {entity_id, tier, category, reason}.\n\nCandidates:\n" +
    JSON.stringify(
      candidates.map((c) => ({
        entity_id: c.entity_id,
        source: c.source_name,
        title: c.title,
        url: c.source_url,
        silent_weight: Boolean(c.is_silent_weight),
        summary: c.summary,
      }))
    );

  try {
    const res = await fetchImpl(GEMINI_INTERACTIONS_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
        "Api-Revision": GEMINI_API_REVISION,
      },
      body: JSON.stringify({
        model: GEMINI_TRIAGE_MODEL,
        input: prompt,
        response_format: {
          type: "text",
          mime_type: "application/json",
        },
      }),
    });
    if (!res.ok) {
      return heuristicTriage(candidates);
    }
    const interaction = (await res.json()) as GeminiInteractionResponse;
    const rawText = extractTextFromInteractionSteps(interaction);
    if (!rawText) {
      return heuristicTriage(candidates);
    }
    const parsed = JSON.parse(
      rawText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim()
    ) as unknown;
    if (!Array.isArray(parsed)) {
      return heuristicTriage(candidates);
    }

    const fallbackMap = new Map(heuristicTriage(candidates).map((d) => [d.entity_id, d]));
    const byId = new Map<string, TriageDecision>();
    for (const item of parsed) {
      if (!item || typeof item !== "object") continue;
      const rec = item as Record<string, unknown>;
      const entityId = String(rec.entity_id || "").trim();
      const tierCheck = TriageTierSchema.safeParse(rec.tier);
      if (!entityId || !tierCheck.success) continue;
      const rawCat = String(rec.category || "");
      const validCat = (RADAR_CATEGORIES as readonly string[]).includes(rawCat)
        ? (rawCat as RadarCategory)
        : (fallbackMap.get(entityId)?.category ?? "Full-Song Gen");
      byId.set(entityId, {
        entity_id: entityId,
        tier: tierCheck.data,
        category: validCat,
        reason: String(rec.reason || "Tier 1 Flash-Lite triage."),
      });
    }

    return candidates.map(
      (c) =>
        byId.get(c.entity_id) ??
        fallbackMap.get(c.entity_id) ?? {
          entity_id: c.entity_id,
          tier: "P2_WATCHLIST",
          category: "Full-Song Gen",
          reason: "Default watchlist fallback.",
        }
    );
  } catch {
    return heuristicTriage(candidates);
  }
}

async function loadCursor(db: D1Database, sourceName: string): Promise<SourceCursorState | null> {
  return db
    .prepare("SELECT * FROM source_cursors WHERE source_name = ?")
    .bind(sourceName)
    .first<SourceCursorState>();
}

async function saveCursor(
  db: D1Database,
  sourceName: string,
  prev: SourceCursorState | null,
  patch: Partial<SourceCursorState>
): Promise<void> {
  const merged: SourceCursorState = {
    source_name: sourceName,
    cursor_value: patch.cursor_value ?? prev?.cursor_value ?? "",
    etag: patch.etag ?? prev?.etag ?? "",
    last_modified: patch.last_modified ?? prev?.last_modified ?? "",
    last_polled_utc: patch.last_polled_utc ?? prev?.last_polled_utc ?? "",
    last_success_utc: patch.last_success_utc ?? prev?.last_success_utc ?? "",
    consecutive_errors: patch.consecutive_errors ?? prev?.consecutive_errors ?? 0,
    backoff_until_utc: patch.backoff_until_utc ?? prev?.backoff_until_utc ?? "",
    metadata_json: patch.metadata_json ?? prev?.metadata_json ?? "{}",
  };
  await db
    .prepare(
      "INSERT OR REPLACE INTO source_cursors " +
        "(source_name, cursor_value, etag, last_modified, last_polled_utc, last_success_utc, " +
        "consecutive_errors, backoff_until_utc, metadata_json) " +
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    .bind(
      merged.source_name,
      merged.cursor_value,
      merged.etag,
      merged.last_modified,
      merged.last_polled_utc,
      merged.last_success_utc,
      merged.consecutive_errors,
      merged.backoff_until_utc,
      merged.metadata_json
    )
    .run();
}

/**
 * 5-Minute Silent-Release Radar Cron Runner:
 * - Isolates EVERY source in its own try/catch with jittered backoff.
 * - Deduplicates via `seen_entities.content_sha256`.
 * - Batches new candidates into free `gemini-3.5-flash-lite` Tier 1 triage.
 * - Writes `S0_SIGNAL` diffs to D1.
 * - Triggers `DEEP_DIVE_WORKFLOW` ONLY for deduplicated `P0_BREAKTHROUGH` / `P1_NOTABLE`
 *   outside the 7-day cooldown.
 * - Executes ZERO Neon Postgres queries on unchanged ticks (or any cron tick!).
 */
export async function runRadarCronTick(
  env: RadarEnv,
  deps: { fetchImpl?: typeof fetch; now?: Date } = {}
): Promise<CronTickSummary> {
  const now = deps.now ?? new Date();
  const tickUtc = now.toISOString();
  const fetchImpl = deps.fetchImpl ?? fetch;
  const cooldownDays = Number.parseInt(env.RADAR_COOLDOWN_DAYS || "", 10) || DEFAULT_COOLDOWN_DAYS;

  const sourcesPolled: string[] = [];
  const sourcesErrored: Array<{ source: string; error: string }> = [];
  const rawCandidates: CandidateEntity[] = [];

  const sourceRunners: Array<{
    name: CandidateEntity["source_name"];
    run: (cursor: SourceCursorState | null) => Promise<SourcePollResult>;
  }> = [
    {
      name: "huggingface",
      run: (cursor) => pollHuggingFace({ hfToken: env.HF_TOKEN, cursor, now, fetchImpl }),
    },
    {
      name: "github",
      run: (cursor) => pollGitHub({ githubToken: env.GITHUB_TOKEN, cursor, now, fetchImpl }),
    },
    {
      name: "hn_algolia",
      run: (cursor) => pollHnAlgolia({ cursor, now, fetchImpl }),
    },
    {
      name: "modelscope",
      run: (cursor) => pollModelScope({ cursor, now, fetchImpl }),
    },
    {
      name: "arxiv",
      run: (cursor) => pollArxiv({ cursor, now, fetchImpl }),
    },
    {
      name: "mvsep",
      run: (cursor) => pollMvsep({ cursor, now, fetchImpl }),
    },
  ];

  for (const source of sourceRunners) {
    let cursor: SourceCursorState | null = null;
    try {
      cursor = await loadCursor(env.RADAR_DB, source.name);
      if (cursor?.backoff_until_utc) {
        const backoffMs = Date.parse(cursor.backoff_until_utc);
        if (!Number.isNaN(backoffMs) && backoffMs > now.getTime()) {
          continue;
        }
      }

      sourcesPolled.push(source.name);
      const result = await source.run(cursor);
      if (result.candidates.length > 0) {
        rawCandidates.push(...result.candidates);
      }

      // Only write cursor when state changed or rate-limit backoff was triggered
      // (preserves zero-write invariant on GitHub 304 / unchanged polls)
      if (result.next_cursor && (result.changed || result.rate_limit_backoff_until_utc)) {
        await saveCursor(env.RADAR_DB, source.name, cursor, result.next_cursor);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      sourcesErrored.push({ source: source.name, error: msg });
      const nextErrCount = Number(cursor?.consecutive_errors ?? 0) + 1;
      await saveCursor(env.RADAR_DB, source.name, cursor, {
        last_polled_utc: tickUtc,
        consecutive_errors: nextErrCount,
        backoff_until_utc: computeJitteredBackoffIso(nextErrCount, now),
      });
    }
  }

  // Deduplicate against seen_entities.content_sha256
  const freshCandidates: Array<{
    candidate: CandidateEntity;
    hash: string;
    existing: SeenEntityRow | null;
  }> = [];
  const batchSeenIds = new Set<string>();

  for (const candidate of rawCandidates) {
    if (batchSeenIds.has(candidate.entity_id)) continue;
    batchSeenIds.add(candidate.entity_id);

    const hash = await computeCandidateContentHash(candidate);
    const existing = await env.RADAR_DB.prepare(
      "SELECT entity_id, content_sha256, is_muted, last_deep_dive_utc FROM seen_entities WHERE entity_id = ?"
    )
      .bind(candidate.entity_id)
      .first<SeenEntityRow>();

    if (existing && existing.content_sha256 === hash) {
      continue; // Exact content hash already seen -> zero-delta
    }
    freshCandidates.push({ candidate, hash, existing: existing ?? null });
  }

  if (freshCandidates.length === 0) {
    return {
      tick_utc: tickUtc,
      sources_polled: sourcesPolled,
      sources_errored: sourcesErrored,
      new_candidates: 0,
      s0_diffs_written: 0,
      workflows_triggered: [],
      zero_delta_tick: true,
    };
  }

  const triageResults = await triageCandidatesWithFlashLite(
    freshCandidates.map((item) => item.candidate),
    { geminiApiKey: env.GEMINI_API_KEY, fetchImpl }
  );
  const triageById = new Map(triageResults.map((t) => [t.entity_id, t]));

  let s0DiffsWritten = 0;
  const workflowsTriggered: string[] = [];

  for (const { candidate, hash, existing } of freshCandidates) {
    const decision = triageById.get(candidate.entity_id) ?? {
      entity_id: candidate.entity_id,
      tier: "P2_WATCHLIST" as const,
      category: (candidate.category_hint || "Full-Song Gen") as RadarCategory,
      reason: "Default watchlist classification.",
    };

    const isMuted = existing?.is_muted === 1;
    const firstSeenUtc = existing ? tickUtc : tickUtc;
    const lastDeepDiveUtc = existing?.last_deep_dive_utc || "";

    await env.RADAR_DB.prepare(
      "INSERT OR REPLACE INTO seen_entities " +
        "(entity_id, source_name, category_hint, title, source_url, content_sha256, triage_tier, " +
        "is_silent_weight, is_muted, first_seen_utc, last_seen_utc, last_deep_dive_utc) " +
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT first_seen_utc FROM seen_entities WHERE entity_id = ?), ?), ?, ?)"
    )
      .bind(
        candidate.entity_id,
        candidate.source_name,
        decision.category,
        candidate.title,
        candidate.source_url,
        hash,
        decision.tier,
        candidate.is_silent_weight ? 1 : 0,
        isMuted ? 1 : 0,
        candidate.entity_id,
        firstSeenUtc,
        tickUtc,
        lastDeepDiveUtc
      )
      .run();

    if (decision.tier === "NOISE" || isMuted) {
      continue;
    }

    const eventId = `s0-${candidate.entity_id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 40)}-${now.getTime()}`;
    await env.RADAR_DB.prepare(
      "INSERT OR REPLACE INTO diff_events_5m " +
        "(event_id, tick_utc, severity, category, entity_id, model_name, source_name, summary, delta_json) " +
        "VALUES (?, ?, 'S0_SIGNAL', ?, ?, ?, ?, ?, ?)"
    )
      .bind(
        eventId,
        tickUtc,
        decision.category,
        candidate.entity_id,
        candidate.title,
        candidate.source_name,
        `[${decision.tier}] ${candidate.title}: ${decision.reason}`,
        JSON.stringify({
          tier: decision.tier,
          is_silent_weight: Boolean(candidate.is_silent_weight),
          source_url: candidate.source_url,
        })
      )
      .run();
    s0DiffsWritten += 1;

    // Trigger DEEP_DIVE_WORKFLOW ONLY for deduplicated P0/P1 outside 7-day cooldown
    const eligibleForDeepDive =
      (decision.tier === "P0_BREAKTHROUGH" || decision.tier === "P1_NOTABLE") &&
      !isWithinCooldown(lastDeepDiveUtc, cooldownDays, now);

    if (eligibleForDeepDive) {
      await env.DEEP_DIVE_WORKFLOW.create({
        id: `dd-${(await sha256Hex(`${candidate.entity_id}:${tickUtc}`)).slice(0, 20)}`,
        params: {
          entity_id: candidate.entity_id,
          source_url: candidate.source_url,
          title: candidate.title,
          source_name: candidate.source_name,
          category_hint: decision.category,
          summary: candidate.summary,
          is_silent_weight: Boolean(candidate.is_silent_weight),
          requested_by: "cron",
        },
      });
      await env.RADAR_DB.prepare("UPDATE seen_entities SET last_deep_dive_utc = ? WHERE entity_id = ?")
        .bind(tickUtc, candidate.entity_id)
        .run();
      workflowsTriggered.push(candidate.entity_id);
    }
  }

  return {
    tick_utc: tickUtc,
    sources_polled: sourcesPolled,
    sources_errored: sourcesErrored,
    new_candidates: freshCandidates.length,
    s0_diffs_written: s0DiffsWritten,
    workflows_triggered: workflowsTriggered,
    zero_delta_tick: false,
  };
}
