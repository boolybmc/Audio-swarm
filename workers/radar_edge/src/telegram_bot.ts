import { neon } from "@neondatabase/serverless";
import {
  DEFAULT_DAILY_BUDGET_CAP_USD,
  getDailySpendSnapshot,
  sha256Hex,
  timingSafeEqualStrings,
  utcDayKey,
} from "./auth_guard";
import {
  GEMINI_API_REVISION,
  GEMINI_CHAT_FALLBACK_MODEL,
  GEMINI_DEEP_DIVE_MODEL,
  GEMINI_INTERACTIONS_API_URL,
  GEMINI_TRIAGE_MODEL,
  extractTextFromInteractionSteps,
  type GeminiInteractionResponse,
} from "./gemini_rubric";
import {
  dispatchDirectorSessionToGitHub,
  findArtistDna,
  generateDirectorBrief,
  loadDirectorConfig,
  saveDirectorConfig,
} from "./producer_director";
import { assertAllowedSourceUrl, inferCategoryHint, RADAR_USER_AGENT } from "./sources";
import type { DiffEventRow, DiffSeverity, LeaderboardRow, RadarEnv } from "./types";

const encoder = new TextEncoder();
const MAX_CALLBACK_BYTES = 64;
const FORWARDED_URL_RE =
  /https?:\/\/(?:www\.)?(?:x\.com|twitter\.com|huggingface\.co|github\.com|arxiv\.org)\/[^\s<>"]+/i;

export type CallbackAction = "dive" | "cmp" | "pr" | "mute";

/**
 * Encodes Telegram inline keyboard `callback_data` strictly within Telegram's 64-byte UTF-8 limit.
 */
export function encodeCallbackData(action: CallbackAction, rawId: string): string {
  const prefix = `${action}:`;
  const cleanId = rawId.trim().replace(/\s+/g, "_");
  const full = `${prefix}${cleanId}`;
  if (encoder.encode(full).byteLength <= MAX_CALLBACK_BYTES) {
    return full;
  }

  let out = prefix;
  for (const ch of cleanId) {
    const next = out + ch;
    if (encoder.encode(next).byteLength > MAX_CALLBACK_BYTES) {
      break;
    }
    out = next;
  }
  return out;
}

export function decodeCallbackData(
  data: string
): { action: CallbackAction; id: string } | null {
  const idx = data.indexOf(":");
  if (idx <= 0) return null;
  const action = data.slice(0, idx);
  const id = data.slice(idx + 1).trim();
  if (!id) return null;
  if (action === "dive" || action === "cmp" || action === "pr" || action === "mute") {
    return { action, id };
  }
  return null;
}

export function parseAllowedChatIds(raw?: string): Set<string> {
  return new Set(
    (raw || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
  );
}

export async function verifyTelegramWebhookSecret(
  headerSecret: string | null | undefined,
  expectedSecret: string | null | undefined
): Promise<boolean> {
  if (!headerSecret || !expectedSecret) return false;
  return timingSafeEqualStrings(headerSecret, expectedSecret);
}

export interface TelegramUpdate {
  update_id: number;
  message?: {
    message_id?: number;
    chat?: { id?: number | string };
    text?: string;
  };
  callback_query?: {
    id: string;
    data?: string;
    message?: { chat?: { id?: number | string } };
  };
}

export function extractChatIdFromUpdate(update: TelegramUpdate): string {
  const msgChat = update.message?.chat?.id;
  if (msgChat !== undefined && msgChat !== null) return String(msgChat);
  const cbChat = update.callback_query?.message?.chat?.id;
  if (cbChat !== undefined && cbChat !== null) return String(cbChat);
  return "";
}

/**
 * Deduplicates Telegram `update_id` in D1 (`telegram_updates_seen`).
 * Returns `true` if this is a brand-new update, `false` if already seen.
 */
export async function deduplicateTelegramUpdate(
  db: D1Database,
  updateId: number,
  chatId: string,
  nowIso: string = new Date().toISOString()
): Promise<boolean> {
  const res = await db
    .prepare(
      "INSERT OR IGNORE INTO telegram_updates_seen (update_id, chat_id, received_utc) VALUES (?, ?, ?)"
    )
    .bind(updateId, chatId, nowIso)
    .run();
  return Number(res.meta?.changes ?? 0) === 1;
}

export async function sendTelegramMessage(
  env: RadarEnv,
  chatId: string,
  text: string,
  options: {
    replyMarkup?: { inline_keyboard: Array<Array<{ text: string; callback_data: string }>> };
    fetchImpl?: typeof fetch;
  } = {}
): Promise<boolean> {
  const botToken = (env.TELEGRAM_BOT_TOKEN || "").trim();
  if (!botToken || !chatId) return false;
  const fetchImpl = options.fetchImpl ?? fetch;
  const res = await fetchImpl(`https://api.telegram.org/bot${botToken}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chat_id: chatId,
      text: text.slice(0, 4000),
      disable_web_page_preview: true,
      ...(options.replyMarkup ? { reply_markup: options.replyMarkup } : {}),
    }),
  });
  return res.ok;
}

async function answerCallbackQuery(
  env: RadarEnv,
  callbackQueryId: string,
  text: string,
  fetchImpl: typeof fetch
): Promise<void> {
  const botToken = (env.TELEGRAM_BOT_TOKEN || "").trim();
  if (!botToken || !callbackQueryId) return;
  await fetchImpl(`https://api.telegram.org/bot${botToken}/answerCallbackQuery`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ callback_query_id: callbackQueryId, text: text.slice(0, 180) }),
  });
}

export function buildAlertInlineKeyboard(row: LeaderboardRow): {
  inline_keyboard: Array<Array<{ text: string; callback_data: string }>>;
} {
  const firstRow = [
    { text: "Deep Dive", callback_data: encodeCallbackData("dive", row.entity_id) },
    { text: "Compare", callback_data: encodeCallbackData("cmp", row.entity_id) },
  ];
  const secondRow: Array<{ text: string; callback_data: string }> = [];
  if (row.commercial_allowed === 1 && row.is_noncommercial === 0) {
    secondRow.push({
      text: "Open Upgrade Issue",
      callback_data: encodeCallbackData("pr", row.entity_id),
    });
  }
  secondRow.push({ text: "Mute", callback_data: encodeCallbackData("mute", row.entity_id) });
  return { inline_keyboard: [firstRow, secondRow] };
}

export async function sendRadarPushAlert(
  env: RadarEnv,
  params: {
    severity: DiffSeverity;
    row: LeaderboardRow;
    reason: string;
    targetChatId?: string;
  },
  fetchImpl: typeof fetch = fetch
): Promise<number> {
  const recipients = params.targetChatId
    ? [params.targetChatId]
    : Array.from(parseAllowedChatIds(env.TELEGRAM_ALLOWED_CHAT_IDS));
  if (recipients.length === 0 || !env.TELEGRAM_BOT_TOKEN) return 0;

  const badge =
    params.severity === "S3_UPGRADE_TRIGGER"
      ? "S3 UPGRADE TRIGGER"
      : params.severity === "S2_ALERT"
        ? "S2 RADAR ALERT"
        : "S1 NOTABLE";

  const deltaSign = params.row.delta_vs_incumbent >= 0 ? "+" : "";
  const lines = [
    `[${badge}] ${params.row.model_name} (${params.row.category})`,
    `Score: ${params.row.composite_score.toFixed(2)} (${deltaSign}${params.row.delta_vs_incumbent.toFixed(2)} vs incumbent) | Rank #${params.row.rank_current}`,
    `License: ${params.row.license} (${params.row.status_badge}) | L4 Fit: ${params.row.l4_fit_score} | VRAM: ${params.row.vram_gb} GB`,
    params.reason,
    params.row.source_url,
  ];
  const keyboard = buildAlertInlineKeyboard(params.row);

  let sent = 0;
  for (const chatId of recipients) {
    const ok = await sendTelegramMessage(env, chatId, lines.join("\n"), {
      replyMarkup: keyboard,
      fetchImpl,
    });
    if (ok) sent += 1;
  }
  return sent;
}

export async function createGitHubUpgradeIssue(
  env: RadarEnv,
  row: LeaderboardRow,
  fetchImpl: typeof fetch = fetch
): Promise<{ created: boolean; url?: string; error?: string }> {
  if (row.is_noncommercial === 1 || row.commercial_allowed === 0) {
    return {
      created: false,
      error: `Blocked: ${row.model_name} is non-commercial (${row.license}) and cannot open a commercial upgrade issue.`,
    };
  }
  const token = (env.GITHUB_TOKEN || "").trim();
  const repo = (env.GITHUB_REPO || "boolybmc/Audio-swarm").trim();
  if (!token) {
    return { created: false, error: "GITHUB_TOKEN not configured on radar worker." };
  }

  const title = `[Radar Upgrade] ${row.category}: ${row.model_name} (${row.composite_score.toFixed(2)}, +${row.delta_vs_incumbent.toFixed(2)})`;
  const body = [
    `## Audio-swarm Radar Commercial Upgrade Candidate`,
    `- **Entity:** \`${row.entity_id}\``,
    `- **Category:** ${row.category} (Rank #${row.rank_current})`,
    `- **Composite Score:** ${row.composite_score.toFixed(2)} (Q=${row.quality_score}, L4=${row.l4_fit_score}, Lic=${row.license_score}, Vel=${row.velocity_score})`,
    `- **Delta vs Incumbent:** ${row.delta_vs_incumbent >= 0 ? "+" : ""}${row.delta_vs_incumbent.toFixed(2)}`,
    `- **License:** ${row.license} (${row.status_badge})`,
    `- **VRAM / Sample Rate:** ${row.vram_gb} GB / ${row.sample_rate_hz} Hz`,
    `- **Source:** ${row.source_url}`,
    row.repo_url ? `- **Repo:** ${row.repo_url}` : "",
    row.dataset_license_notice ? `- **Dataset Notice:** ${row.dataset_license_notice}` : "",
    "",
    `### Summary`,
    row.summary,
  ]
    .filter(Boolean)
    .join("\n");

  const res = await fetchImpl(`https://api.github.com/repos/${repo}/issues`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "Content-Type": "application/json",
      "User-Agent": RADAR_USER_AGENT,
    },
    body: JSON.stringify({
      title,
      body,
      labels: ["radar-upgrade", "audio-model"],
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    return { created: false, error: `GitHub Issues HTTP ${res.status}: ${errText.slice(0, 160)}` };
  }
  const data = (await res.json()) as { html_url?: string };
  return { created: true, url: data.html_url };
}

async function handleAskCommand(
  env: RadarEnv,
  chatId: string,
  question: string,
  fetchImpl: typeof fetch,
  neonFactory: typeof neon
): Promise<string> {
  const apiKey = (env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    return "GEMINI_API_KEY is not configured on the radar worker.";
  }

  let previousInteractionId: string | null = null;
  if (env.RADAR_NEON_DATABASE_URL?.trim()) {
    try {
      const sql = neonFactory(env.RADAR_NEON_DATABASE_URL.trim());
      const rows = (await sql`
        SELECT previous_interaction_id
        FROM chat_sessions
        WHERE channel = 'telegram' AND chat_key = ${chatId}
        LIMIT 1
      `) as Array<{ previous_interaction_id?: string | null }>;
      previousInteractionId = rows[0]?.previous_interaction_id ?? null;
    } catch {
      previousInteractionId = null;
    }
  }

  const lbRes = await env.RADAR_DB.prepare(
    "SELECT category, rank_current, model_name, composite_score, license, status_badge " +
      "FROM leaderboard_live WHERE rank_current <= 2 ORDER BY category ASC, rank_current ASC"
  ).all<Pick<LeaderboardRow, "category" | "rank_current" | "model_name" | "composite_score" | "license" | "status_badge">>();
  const contextLines = (lbRes.results ?? [])
    .map(
      (r) =>
        `${r.category} #${r.rank_current}: ${r.model_name} (${r.composite_score}, ${r.license}, ${r.status_badge})`
    )
    .join("\n");

  const promptInput = `Audio-swarm Live Radar Context:\n${contextLines}\n\nProducer Question:\n${question}`;
  const attempts: Array<{ model: string; withTools: boolean; withPrev: boolean; thinkingLevel?: "high" }> = [
    { model: GEMINI_DEEP_DIVE_MODEL, withTools: true, withPrev: true, thinkingLevel: "high" },
    { model: GEMINI_CHAT_FALLBACK_MODEL, withTools: false, withPrev: false },
    { model: GEMINI_TRIAGE_MODEL, withTools: false, withPrev: false },
  ];

  let res: Response | null = null;
  let modelUsed = GEMINI_DEEP_DIVE_MODEL;
  for (const attempt of attempts) {
    const genConfig: Record<string, unknown> = { max_output_tokens: 4096 };
    if (attempt.thinkingLevel) {
      genConfig.thinking_level = attempt.thinkingLevel;
    }
    const body: Record<string, unknown> = {
      model: attempt.model,
      input: promptInput,
      generation_config: genConfig,
    };
    if (attempt.withTools) {
      body.tools = [{ type: "google_search" }, { type: "url_context" }];
    }
    if (attempt.withPrev && previousInteractionId) {
      body.previous_interaction_id = previousInteractionId;
    }

    const candidateRes = await fetchImpl(GEMINI_INTERACTIONS_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
        "Api-Revision": GEMINI_API_REVISION,
      },
      body: JSON.stringify(body),
    });
    res = candidateRes;
    if (candidateRes.ok) {
      modelUsed = attempt.model;
      break;
    }
    if (candidateRes.status !== 429) {
      break;
    }
  }
  if (!res || !res.ok) {
    return `Gemini /ask failed (HTTP ${res?.status ?? 502}).`;
  }

  const interaction = (await res.json()) as GeminiInteractionResponse;
  const answer = extractTextFromInteractionSteps(interaction) || "No response text returned.";

  if (interaction.id && env.RADAR_NEON_DATABASE_URL?.trim()) {
    try {
      const sql = neonFactory(env.RADAR_NEON_DATABASE_URL.trim());
      await sql`
        INSERT INTO chat_sessions (
          session_id, channel, chat_key, previous_interaction_id, last_model, last_thinking_level, turn_count, updated_utc
        ) VALUES (
          ${`tg:${chatId}`}, 'telegram', ${chatId}, ${interaction.id}, ${modelUsed}, 'high', 1, NOW()
        )
        ON CONFLICT (channel, chat_key) DO UPDATE SET
          previous_interaction_id = EXCLUDED.previous_interaction_id,
          last_model = EXCLUDED.last_model,
          turn_count = chat_sessions.turn_count + 1,
          updated_utc = NOW()
      `;
    } catch {
      // Fail-soft if Neon cold wakeup is temporarily unavailable
    }
  }

  return answer;
}

export async function processTelegramUpdate(
  env: RadarEnv,
  update: TelegramUpdate,
  deps: { fetchImpl?: typeof fetch; neonClientFactory?: typeof neon; now?: Date } = {}
): Promise<string> {
  const fetchImpl = deps.fetchImpl ?? fetch;
  const neonFactory = deps.neonClientFactory ?? neon;
  const now = deps.now ?? new Date();
  const chatId = extractChatIdFromUpdate(update);
  if (!chatId) return "ignored_no_chat";

  // 1. Inline keyboard callback_query
  if (update.callback_query) {
    const cb = update.callback_query;
    const decoded = decodeCallbackData(String(cb.data || ""));
    if (!decoded) {
      await answerCallbackQuery(env, cb.id, "Unknown action", fetchImpl);
      return "invalid_callback";
    }

    const row = await env.RADAR_DB.prepare(
      "SELECT * FROM leaderboard_live WHERE entity_id = ? OR entity_id LIKE ? LIMIT 1"
    )
      .bind(decoded.id, `${decoded.id}%`)
      .first<LeaderboardRow>();

    if (decoded.action === "dive") {
      const targetEntity = row?.entity_id || decoded.id;
      const targetUrl = row?.source_url || `https://huggingface.co/${decoded.id}`;
      await env.DEEP_DIVE_WORKFLOW.create({
        id: `tg-dive-${(await sha256Hex(`${targetEntity}:${now.toISOString()}`)).slice(0, 18)}`,
        params: {
          entity_id: targetEntity,
          source_url: targetUrl,
          title: row?.model_name || targetEntity,
          source_name: "manual",
          category_hint: row?.category || "",
          requested_by: "telegram",
          reply_chat_id: chatId,
        },
      });
      await answerCallbackQuery(env, cb.id, `Queued xhigh dive for ${targetEntity}`, fetchImpl);
      await sendTelegramMessage(env, chatId, `Queued Gemini 4 Neon xhigh audit for ${targetEntity}.`, {
        fetchImpl,
      });
      return "callback_dive";
    }

    if (decoded.action === "cmp") {
      if (!row) {
        await answerCallbackQuery(env, cb.id, "Model not found in leaderboard", fetchImpl);
        return "callback_cmp_missing";
      }
      const incumbent = await env.RADAR_DB.prepare(
        "SELECT * FROM leaderboard_live WHERE category = ? AND is_incumbent = 1 LIMIT 1"
      )
        .bind(row.category)
        .first<LeaderboardRow>();
      const incText = incumbent
        ? `${incumbent.model_name} (${incumbent.composite_score.toFixed(2)}, ${incumbent.license})`
        : "None";
      await answerCallbackQuery(env, cb.id, "Comparison sent", fetchImpl);
      await sendTelegramMessage(
        env,
        chatId,
        [
          `Compare [${row.category}]:`,
          `Candidate: ${row.model_name} — ${row.composite_score.toFixed(2)} (Q:${row.quality_score} L4:${row.l4_fit_score} Lic:${row.license_score} Vel:${row.velocity_score})`,
          `Incumbent: ${incText}`,
          `Delta: ${row.delta_vs_incumbent >= 0 ? "+" : ""}${row.delta_vs_incumbent.toFixed(2)} | Badge: ${row.status_badge}`,
        ].join("\n"),
        { fetchImpl }
      );
      return "callback_cmp";
    }

    if (decoded.action === "pr") {
      if (!row) {
        await answerCallbackQuery(env, cb.id, "Model not found in leaderboard", fetchImpl);
        return "callback_pr_missing";
      }
      const issueRes = await createGitHubUpgradeIssue(env, row, fetchImpl);
      await answerCallbackQuery(
        env,
        cb.id,
        issueRes.created ? "GitHub Upgrade Issue opened" : issueRes.error || "Issue failed",
        fetchImpl
      );
      await sendTelegramMessage(
        env,
        chatId,
        issueRes.created
          ? `Opened Upgrade Issue for ${row.model_name}: ${issueRes.url}`
          : `Could not open Upgrade Issue: ${issueRes.error}`,
        { fetchImpl }
      );
      return issueRes.created ? "callback_pr_created" : "callback_pr_blocked";
    }

    if (decoded.action === "mute") {
      await env.RADAR_DB.prepare(
        "UPDATE seen_entities SET is_muted = 1 WHERE entity_id = ? OR entity_id LIKE ?"
      )
        .bind(decoded.id, `${decoded.id}%`)
        .run();
      await answerCallbackQuery(env, cb.id, `Muted ${decoded.id}`, fetchImpl);
      await sendTelegramMessage(env, chatId, `Muted alerts for ${decoded.id}.`, { fetchImpl });
      return "callback_mute";
    }
  }

  // 2. Text commands & direct URL forwarding
  const text = String(update.message?.text || "").trim();
  if (!text) return "empty_message";

  if (text.startsWith("/top")) {
    const filterCat = text.replace(/^\/top(@\S+)?/i, "").trim();
    const res = filterCat
      ? await env.RADAR_DB.prepare(
          "SELECT * FROM leaderboard_live WHERE LOWER(category) LIKE ? ORDER BY rank_current ASC LIMIT 10"
        )
          .bind(`%${filterCat.toLowerCase()}%`)
          .all<LeaderboardRow>()
      : await env.RADAR_DB.prepare(
          "SELECT * FROM leaderboard_live WHERE rank_current <= 2 ORDER BY category ASC, rank_current ASC LIMIT 21"
        ).all<LeaderboardRow>();
    const rows = res.results ?? [];
    const reply =
      rows.length === 0
        ? "No leaderboard entries matched."
        : rows
            .map(
              (r) =>
                `[${r.category}] #${r.rank_current} ${r.model_name} — ${r.composite_score.toFixed(2)} (${r.status_badge} | ${r.license})`
            )
            .join("\n");
    await sendTelegramMessage(env, chatId, reply, { fetchImpl });
    return "cmd_top";
  }

  if (text.startsWith("/diff")) {
    const res = await env.RADAR_DB.prepare(
      "SELECT * FROM diff_events_5m ORDER BY tick_utc DESC LIMIT 10"
    ).all<DiffEventRow>();
    const rows = res.results ?? [];
    const reply =
      rows.length === 0
        ? "No 5-minute diff events recorded yet."
        : rows
            .map((e) => `[${e.severity}] ${e.tick_utc.slice(11, 16)}Z | ${e.category} | ${e.summary}`)
            .join("\n");
    await sendTelegramMessage(env, chatId, reply, { fetchImpl });
    return "cmd_diff";
  }

  if (text.startsWith("/budget")) {
    const cap = Number.parseFloat(env.DAILY_BUDGET_CAP_USD || "") || DEFAULT_DAILY_BUDGET_CAP_USD;
    const snap = await getDailySpendSnapshot(env.RADAR_DB, utcDayKey(now), cap);
    await sendTelegramMessage(
      env,
      chatId,
      `Radar Daily Budget (${snap.day_utc}):\n` +
        `Spent: $${snap.spent_usd.toFixed(4)} | Reserved: $${snap.reserved_usd.toFixed(4)} | Cap: $${snap.hard_cap_usd.toFixed(2)}\n` +
        `Remaining: $${snap.remaining_usd.toFixed(4)} | Deep Dives: ${snap.deep_dive_count} | Deferred: ${snap.deferred_count}`,
      { fetchImpl }
    );
    return "cmd_budget";
  }

  if (text.startsWith("/ask")) {
    const question = text.replace(/^\/ask(@\S+)?/i, "").trim();
    if (!question) {
      await sendTelegramMessage(env, chatId, "Usage: /ask <audio AI research question>", {
        fetchImpl,
      });
      return "cmd_ask_empty";
    }
    const answer = await handleAskCommand(env, chatId, question, fetchImpl, neonFactory);
    await sendTelegramMessage(env, chatId, answer, { fetchImpl });
    return "cmd_ask";
  }

  if (text.startsWith("/dive")) {
    const target = text.replace(/^\/dive(@\S+)?/i, "").trim();
    if (!target) {
      await sendTelegramMessage(env, chatId, "Usage: /dive <model_or_url>", { fetchImpl });
      return "cmd_dive_empty";
    }
    const url = /^https?:\/\//i.test(target)
      ? assertAllowedSourceUrl(target)
      : `https://huggingface.co/${target}`;
    const entityId = /^https?:\/\//i.test(target)
      ? `url:${(await sha256Hex(url)).slice(0, 16)}`
      : `hf:${target}`;
    await env.DEEP_DIVE_WORKFLOW.create({
      id: `tg-dive-${(await sha256Hex(`${entityId}:${now.toISOString()}`)).slice(0, 18)}`,
      params: {
        entity_id: entityId,
        source_url: url,
        title: target,
        source_name: "manual",
        category_hint: inferCategoryHint(target),
        requested_by: "telegram",
        reply_chat_id: chatId,
      },
    });
    await sendTelegramMessage(
      env,
      chatId,
      `Queued Gemini 4 Neon Flex xhigh deep dive for ${target}.`,
      { fetchImpl }
    );
    return "cmd_dive";
  }

  if (text.startsWith("/director")) {
    const args = text.replace(/^\/director(@\S+)?/i, "").trim();
    const parts = args ? args.split(/\s+/) : [];
    const sub = (parts[0] || "status").toLowerCase();
    const rest = parts.slice(1).join(" ").trim();
    const cfg = await loadDirectorConfig(env.RADAR_DB, now);

    if (sub === "on") {
      const updated = await saveDirectorConfig(
        env.RADAR_DB,
        { enabled: true, rights_attestation_confirmed: true },
        now
      );
      await sendTelegramMessage(
        env,
        chatId,
        `🎛️ Autonomous Producer Director ENABLED (every ${updated.cadence_hours}h · ${updated.mode}).\n` +
          `Genres: ${updated.genres.join(", ")}\n` +
          `Daily cap: $${updated.daily_budget_cap_usd.toFixed(2)} (Session cap: $${updated.session_budget_cap_usd.toFixed(2)})\n` +
          `Next session due: ${updated.next_due_utc || "next 5-min tick"}`,
        { fetchImpl }
      );
      return "cmd_director_on";
    }

    if (sub === "off") {
      await saveDirectorConfig(env.RADAR_DB, { enabled: false }, now);
      await sendTelegramMessage(
        env,
        chatId,
        "⏸️ Autonomous Producer Director PAUSED. Continuous scheduling is OFF ($0 GPU spend).",
        { fetchImpl }
      );
      return "cmd_director_off";
    }

    if (sub === "brief") {
      const artistMatch = rest ? findArtistDna(rest) : null;
      const brief = await generateDirectorBrief(
        {
          target_genre: artistMatch?.genre ?? cfg.genres[0] ?? "uk_garage",
          artists: rest ? rest.split(",").map((s) => s.trim()).filter(Boolean) : [],
          favorite_artists: cfg.favorite_artists,
          preferred_engine: cfg.preferred_engine,
        },
        env,
        { fetchImpl }
      );
      await sendTelegramMessage(
        env,
        chatId,
        `🎛️ Director Brief: ${brief.title_concept}\n` +
          `Engine: ${brief.engine} · Twist: ${brief.originality_twist_label}\n\n` +
          `${brief.describe_your_track_prompt}`,
        { fetchImpl }
      );
      return "cmd_director_brief";
    }

    if (sub === "run") {
      const requested = rest ? rest.split(",").map((s) => s.trim()).filter(Boolean) : [];
      const res = await dispatchDirectorSessionToGitHub(
        env,
        { ...cfg, rights_attestation_confirmed: true },
        { requested_artists: requested, trigger: "telegram", nowDate: now, fetchImpl }
      );
      if (!res.ok || !res.brief) {
        await sendTelegramMessage(
          env,
          chatId,
          `Director dispatch failed: ${res.error || "unknown error"}`,
          { fetchImpl }
        );
        return "cmd_director_run_error";
      }
      await sendTelegramMessage(
        env,
        chatId,
        `🚀 Dispatched Autonomous Producer Director!\n` +
          `Concept: ${res.brief.title_concept}\n` +
          `Engine: ${res.brief.engine} · Club Humanizer + 16-Bar DJ Mix ON\n` +
          `Twist: ${res.brief.originality_twist_label}`,
        { fetchImpl }
      );
      return "cmd_director_run";
    }

    await sendTelegramMessage(
      env,
      chatId,
      `🎛️ Autonomous Producer Director: ${cfg.enabled ? "ACTIVE (Continuous)" : "PAUSED"}\n` +
        `Mode: ${cfg.mode} | Cadence: every ${cfg.cadence_hours}h | Engine: ${cfg.preferred_engine}\n` +
        `Genres: ${cfg.genres.join(", ")}\n` +
        `Today Spend: $${cfg.today_spent_usd.toFixed(2)} / $${cfg.daily_budget_cap_usd.toFixed(2)}\n` +
        `Sessions Dispatched: ${cfg.total_sessions_dispatched}\n` +
        `Commands: /director on | /director off | /director brief [artist] | /director run [artist]`,
      { fetchImpl }
    );
    return "cmd_director_status";
  }

  // Direct URL forwarding (X/Twitter, HF, GitHub, arXiv)
  const urlMatch = FORWARDED_URL_RE.exec(text);
  if (urlMatch && urlMatch[0]) {
    const safeUrl = assertAllowedSourceUrl(urlMatch[0]);
    const entityId = `url:${(await sha256Hex(safeUrl)).slice(0, 16)}`;
    await env.DEEP_DIVE_WORKFLOW.create({
      id: `tg-url-${(await sha256Hex(`${entityId}:${now.toISOString()}`)).slice(0, 18)}`,
      params: {
        entity_id: entityId,
        source_url: safeUrl,
        title: safeUrl,
        source_name: "manual",
        category_hint: inferCategoryHint(text),
        summary: text.slice(0, 300),
        requested_by: "telegram",
        reply_chat_id: chatId,
      },
    });
    await sendTelegramMessage(
      env,
      chatId,
      `Detected forwarded URL — queued Gemini 4 Neon xhigh audit:\n${safeUrl}`,
      { fetchImpl }
    );
    return "forwarded_url_dive";
  }

  await sendTelegramMessage(
    env,
    chatId,
    "Commands: /director [on|off|brief|run] | /top [category] | /diff | /dive <model_or_url> | /ask <question> | /budget — or forward any HF/GitHub/arXiv/X URL.",
    { fetchImpl }
  );
  return "help";
}
