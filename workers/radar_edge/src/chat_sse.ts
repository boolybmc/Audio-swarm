import { neon } from "@neondatabase/serverless";
import type { Context } from "hono";
import { z } from "zod";
import { sha256Hex } from "./auth_guard";
import {
  GEMINI_API_REVISION,
  GEMINI_CHAT_FALLBACK_MODEL,
  GEMINI_DEEP_DIVE_MODEL,
  GEMINI_INTERACTIONS_API_URL,
  GEMINI_TRIAGE_MODEL,
  extractTextFromInteractionSteps,
  type GeminiInteractionResponse,
} from "./gemini_rubric";
import { assertAllowedSourceUrl, inferCategoryHint } from "./sources";
import type { LeaderboardRow, RadarEnv } from "./types";

const encoder = new TextEncoder();

export const ChatStreamRequestSchema = z.object({
  message: z.string().min(1).max(8000),
  session_id: z.string().min(1).max(120).optional(),
  mode: z.enum(["high", "xhigh"]).default("high"),
  url: z.string().url().optional(),
});

export const DiveRequestSchema = z.object({
  target: z.string().min(1).max(2048),
  title: z.string().max(240).optional(),
  category_hint: z.string().max(64).optional(),
});

function formatSseEvent(event: string, data: Record<string, unknown>): Uint8Array {
  return encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

/**
 * `POST /api/radar/chat/stream` (JWT protected):
 * - Default `mode: "high"`: SSE streaming Gemini 4 Neon `thinking_level: "high"` with
 *   Neon `chat_sessions.previous_interaction_id` continuity + live D1 leaderboard context.
 * - `mode: "xhigh"`: queues durable `DEEP_DIVE_WORKFLOW` asynchronously and emits SSE status.
 */
export async function handleChatStream(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch; neonClientFactory?: typeof neon } = {}
): Promise<Response> {
  const fetchImpl = deps.fetchImpl ?? fetch;
  const neonFactory = deps.neonClientFactory ?? neon;

  let rawBody: unknown;
  try {
    rawBody = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON payload" }, 400);
  }
  const parsed = ChatStreamRequestSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json({ error: "Validation failed", details: parsed.error.flatten() }, 400);
  }

  const { message, mode, url } = parsed.data;
  const sessionKey = parsed.data.session_id || "studio-default";
  const nowIso = new Date().toISOString();

  // Optional async Extra High deep-dive workflow mode
  if (mode === "xhigh") {
    const safeUrl = url
      ? assertAllowedSourceUrl(url)
      : `https://huggingface.co/models?search=${encodeURIComponent(message.slice(0, 80))}`;
    const entityId = `studio:${(await sha256Hex(`${safeUrl}:${message}`)).slice(0, 16)}`;
    const wf = await c.env.DEEP_DIVE_WORKFLOW.create({
      id: `studio-xhigh-${(await sha256Hex(`${entityId}:${nowIso}`)).slice(0, 18)}`,
      params: {
        entity_id: entityId,
        source_url: safeUrl,
        title: message.slice(0, 140),
        source_name: "manual",
        category_hint: inferCategoryHint(message),
        summary: message,
        requested_by: "studio",
      },
    });

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          formatSseEvent("meta", {
            mode: "xhigh",
            workflow_id: wf.id,
            entity_id: entityId,
            session_id: sessionKey,
          })
        );
        controller.enqueue(
          formatSseEvent("delta", {
            text: `Queued Gemini 4 Neon Flex Extra High background workflow (${wf.id}) for ${entityId}. Results will land in the 5-min Diff Ledger and 7-Category Leaderboard automatically.`,
          })
        );
        controller.enqueue(formatSseEvent("done", { workflow_id: wf.id, status: "queued" }));
        controller.close();
      },
    });

    return new Response(stream, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
      },
    });
  }

  // Standard interactive `high` mode with Neon `previous_interaction_id` continuity
  const apiKey = (c.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    return c.json({ error: "GEMINI_API_KEY is not configured on this worker" }, 503);
  }

  let previousInteractionId: string | null = null;
  if (c.env.RADAR_NEON_DATABASE_URL?.trim()) {
    try {
      const sql = neonFactory(c.env.RADAR_NEON_DATABASE_URL.trim());
      const rows = (await sql`
        SELECT previous_interaction_id
        FROM chat_sessions
        WHERE channel = 'studio' AND chat_key = ${sessionKey}
        LIMIT 1
      `) as Array<{ previous_interaction_id?: string | null }>;
      previousInteractionId = rows[0]?.previous_interaction_id ?? null;
    } catch {
      previousInteractionId = null;
    }
  }

  const lbRes = await c.env.RADAR_DB.prepare(
    "SELECT category, rank_current, model_name, composite_score, license, status_badge " +
      "FROM leaderboard_live WHERE rank_current <= 2 ORDER BY category ASC, rank_current ASC"
  ).all<
    Pick<
      LeaderboardRow,
      "category" | "rank_current" | "model_name" | "composite_score" | "license" | "status_badge"
    >
  >();
  const contextText = (lbRes.results ?? [])
    .map(
      (r) =>
        `- ${r.category} #${r.rank_current}: ${r.model_name} (${r.composite_score}, ${r.license}, ${r.status_badge})`
    )
    .join("\n");

  const promptInput = `Audio-swarm Live Radar Snapshot:\n${contextText}\n\nStudio Research Prompt:\n${message}${url ? `\nReference URL: ${assertAllowedSourceUrl(url)}` : ""}`;
  const attempts: Array<{ model: string; withTools: boolean; withPrev: boolean; thinkingLevel?: "high" }> = [
    { model: GEMINI_DEEP_DIVE_MODEL, withTools: true, withPrev: true, thinkingLevel: "high" },
    { model: GEMINI_CHAT_FALLBACK_MODEL, withTools: false, withPrev: false },
    { model: GEMINI_TRIAGE_MODEL, withTools: false, withPrev: false },
  ];

  let geminiRes: Response | null = null;
  let modelUsed = GEMINI_DEEP_DIVE_MODEL;
  let lastErrText = "";
  for (const attempt of attempts) {
    const genConfig: Record<string, unknown> = { max_output_tokens: 8192 };
    if (attempt.thinkingLevel) {
      genConfig.thinking_level = attempt.thinkingLevel;
    }
    const reqPayload: Record<string, unknown> = {
      model: attempt.model,
      input: promptInput,
      generation_config: genConfig,
    };
    if (attempt.withTools) {
      reqPayload.tools = [{ type: "google_search" }, { type: "url_context" }];
    }
    if (attempt.withPrev && previousInteractionId) {
      reqPayload.previous_interaction_id = previousInteractionId;
    }

    const res = await fetchImpl(GEMINI_INTERACTIONS_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
        "Api-Revision": GEMINI_API_REVISION,
      },
      body: JSON.stringify(reqPayload),
    });
    if (res.ok) {
      geminiRes = res;
      modelUsed = attempt.model;
      break;
    }
    lastErrText = await res.text();
    geminiRes = res;
    if (res.status !== 429) {
      break;
    }
  }

  if (!geminiRes || !geminiRes.ok) {
    return c.json(
      {
        error: `Gemini research chat HTTP ${geminiRes?.status ?? 502}`,
        detail: lastErrText.slice(0, 200),
      },
      502
    );
  }

  const interaction = (await geminiRes.json()) as GeminiInteractionResponse;
  const answerText =
    extractTextFromInteractionSteps(interaction) || "No assistant text found in interaction steps.";

  if (interaction.id && c.env.RADAR_NEON_DATABASE_URL?.trim()) {
    try {
      const sql = neonFactory(c.env.RADAR_NEON_DATABASE_URL.trim());
      await sql`
        INSERT INTO chat_sessions (
          session_id, channel, chat_key, previous_interaction_id, last_model, last_thinking_level, turn_count, updated_utc
        ) VALUES (
          ${`studio:${sessionKey}`}, 'studio', ${sessionKey}, ${interaction.id}, ${modelUsed}, 'high', 1, NOW()
        )
        ON CONFLICT (channel, chat_key) DO UPDATE SET
          previous_interaction_id = EXCLUDED.previous_interaction_id,
          last_model = EXCLUDED.last_model,
          turn_count = chat_sessions.turn_count + 1,
          updated_utc = NOW()
      `;
    } catch {
      // Fail-soft on cold Neon session write
    }
  }

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(
        formatSseEvent("meta", {
          mode: "high",
          model: modelUsed,
          session_id: sessionKey,
          interaction_id: interaction.id || null,
          previous_interaction_id: previousInteractionId,
        })
      );
      // Stream in readable chunks for responsive Studio rendering
      const chunkSize = 240;
      for (let i = 0; i < answerText.length; i += chunkSize) {
        controller.enqueue(formatSseEvent("delta", { text: answerText.slice(i, i + chunkSize) }));
      }
      controller.enqueue(
        formatSseEvent("done", {
          interaction_id: interaction.id || null,
          model: modelUsed,
          status: "completed",
        })
      );
      controller.close();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
    },
  });
}

/**
 * `POST /api/radar/dive` (JWT protected):
 * Queues a durable Gemini 4 Neon Flex Extra High audit for a pasted URL or model slug.
 */
export async function handleManualDive(c: Context<{ Bindings: RadarEnv }>): Promise<Response> {
  let rawBody: unknown;
  try {
    rawBody = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON payload" }, 400);
  }
  const parsed = DiveRequestSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json({ error: "Validation failed", details: parsed.error.flatten() }, 400);
  }

  const target = parsed.data.target.trim();
  let sourceUrl: string;
  try {
    sourceUrl = /^https?:\/\//i.test(target)
      ? assertAllowedSourceUrl(target)
      : `https://huggingface.co/${target}`;
  } catch (err) {
    return c.json({ error: err instanceof Error ? err.message : "Invalid URL" }, 400);
  }

  const nowIso = new Date().toISOString();
  const entityId = /^https?:\/\//i.test(target)
    ? `url:${(await sha256Hex(sourceUrl)).slice(0, 16)}`
    : `hf:${target}`;
  const title = (parsed.data.title || target).slice(0, 180);
  const categoryHint = parsed.data.category_hint || inferCategoryHint(`${title} ${sourceUrl}`);

  const wf = await c.env.DEEP_DIVE_WORKFLOW.create({
    id: `manual-dive-${(await sha256Hex(`${entityId}:${nowIso}`)).slice(0, 18)}`,
    params: {
      entity_id: entityId,
      source_url: sourceUrl,
      title,
      source_name: "manual",
      category_hint: categoryHint,
      summary: `Manual Studio Paste-URL-to-Audit request: ${sourceUrl}`,
      requested_by: "studio",
    },
  });

  await c.env.RADAR_DB.prepare(
    "INSERT OR REPLACE INTO diff_events_5m " +
      "(event_id, tick_utc, severity, category, entity_id, model_name, source_name, summary, delta_json) " +
      "VALUES (?, ?, 'S0_SIGNAL', ?, ?, ?, 'manual', ?, ?)"
  )
    .bind(
      `manual-${(await sha256Hex(`${entityId}:${nowIso}`)).slice(0, 16)}`,
      nowIso,
      categoryHint || "Full-Song Gen",
      entityId,
      title,
      `Queued Gemini 4 Neon xhigh audit for ${title}`,
      JSON.stringify({ workflow_id: wf.id, source_url: sourceUrl })
    )
    .run();

  return c.json(
    {
      status: "queued",
      workflow_id: wf.id,
      entity_id: entityId,
      source_url: sourceUrl,
    },
    202
  );
}
