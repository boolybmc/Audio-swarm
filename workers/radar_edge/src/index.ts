import { type Context, Hono } from "hono";
import { z } from "zod";
import {
  DEFAULT_DAILY_BUDGET_CAP_USD,
  JWT_TTL_SECONDS,
  STUDIO_JWT_TTL_SECONDS,
  createRadarCorsMiddleware,
  enforceRateLimit,
  getDailySpendSnapshot,
  requireRadarJwtMiddleware,
  sha256Hex,
  signRadarJwt,
  utcDayKey,
  verifyPassphrase,
} from "./auth_guard";
import { handleChatStream, handleManualDive } from "./chat_sse";
import { runRadarCronTick } from "./cron_radar";
import {
  parseHuggingFaceWebhookCandidate,
  verifyHuggingFaceWebhookSecret,
  type HuggingFaceWebhookPayload,
} from "./sources";
import {
  getStudioCapabilities,
  handleStudioDispatch,
  handleStudioDriveFiles,
  handleStudioDriveStream,
  handleStudioDriveUpload,
  handleStudioFile,
  handleStudioRuns,
} from "./studio_proxy";
import {
  handleDirectorBrief,
  handleDirectorCatalog,
  handleDirectorGetConfig,
  handleDirectorPutConfig,
  handleDirectorRunNow,
  runProducerDirectorTick,
} from "./producer_director";
import {
  deduplicateTelegramUpdate,
  extractChatIdFromUpdate,
  parseAllowedChatIds,
  processTelegramUpdate,
  sendTelegramMessage,
  verifyTelegramWebhookSecret,
  type TelegramUpdate,
} from "./telegram_bot";
import { RADAR_CATEGORIES, type DiffEventRow, type LeaderboardRow, type RadarEnv } from "./types";
import { RadarDeepDiveWorkflow } from "./workflow_deep_dive";

const AuthRequestSchema = z.object({
  passphrase: z.string().min(1).max(256),
});

export function createRadarApp(deps: { fetchImpl?: typeof fetch } = {}) {
  const app = new Hono<{ Bindings: RadarEnv }>();

  // 1. CORS middleware mounted STRICTLY BEFORE any auth middleware (allows https://boolybmc.github.io)
  app.use("/*", createRadarCorsMiddleware());

  // 2. Read-only hot routes — strictly D1 ONLY (ZERO Neon Postgres wakeups on reads!)
  app.get("/api/radar/health", async (c) => {
    const cap = Number.parseFloat(c.env.DAILY_BUDGET_CAP_USD || "") || DEFAULT_DAILY_BUDGET_CAP_USD;
    const [budget, lbCount, diffCount, cursorCount] = await Promise.all([
      getDailySpendSnapshot(c.env.RADAR_DB, utcDayKey(), cap),
      c.env.RADAR_DB.prepare("SELECT COUNT(*) AS cnt FROM leaderboard_live").first<{ cnt: number }>(),
      c.env.RADAR_DB.prepare("SELECT COUNT(*) AS cnt FROM diff_events_5m").first<{ cnt: number }>(),
      c.env.RADAR_DB.prepare("SELECT COUNT(*) AS cnt FROM source_cursors").first<{ cnt: number }>(),
    ]);

    return c.json({
      status: "ok",
      service: "audio-swarm-radar-edge",
      read_plane: "cloudflare_d1_only",
      neon_queried: false,
      categories: RADAR_CATEGORIES,
      counts: {
        leaderboard_models: Number(lbCount?.cnt ?? 0),
        diff_events: Number(diffCount?.cnt ?? 0),
        active_cursors: Number(cursorCount?.cnt ?? 0),
      },
      daily_budget: budget,
      studio: getStudioCapabilities(c.env),
      timestamp_utc: new Date().toISOString(),
    });
  });

  app.get("/api/studio/status", (c) => {
    return c.json({
      status: "ok",
      neon_queried: false,
      ...getStudioCapabilities(c.env),
      timestamp_utc: new Date().toISOString(),
    });
  });

  app.get("/api/radar/leaderboard", async (c) => {
    const category = (c.req.query("category") || "").trim();
    const res = category
      ? await c.env.RADAR_DB.prepare(
          "SELECT * FROM leaderboard_live WHERE category = ? ORDER BY rank_current ASC, entity_id ASC"
        )
          .bind(category)
          .all<LeaderboardRow>()
      : await c.env.RADAR_DB.prepare(
          "SELECT * FROM leaderboard_live ORDER BY category ASC, rank_current ASC, entity_id ASC"
        ).all<LeaderboardRow>();

    return c.json({
      categories: RADAR_CATEGORIES,
      neon_queried: false,
      models: res.results ?? [],
      updated_utc: new Date().toISOString(),
    });
  });

  app.get("/api/radar/diffs", async (c) => {
    const rawLimit = Number.parseInt(c.req.query("limit") || "40", 10);
    const limit = Math.max(1, Math.min(100, Number.isFinite(rawLimit) ? rawLimit : 40));
    const severity = (c.req.query("severity") || "").trim();

    const res = severity
      ? await c.env.RADAR_DB.prepare(
          "SELECT * FROM diff_events_5m WHERE severity = ? ORDER BY tick_utc DESC LIMIT ?"
        )
          .bind(severity, limit)
          .all<DiffEventRow>()
      : await c.env.RADAR_DB.prepare(
          "SELECT * FROM diff_events_5m ORDER BY tick_utc DESC LIMIT ?"
        )
          .bind(limit)
          .all<DiffEventRow>();

    return c.json({
      neon_queried: false,
      events: res.results ?? [],
      count: (res.results ?? []).length,
    });
  });

  // 3. Passphrase Auth -> HMAC-HS256 JWT (PBKDF2 + timingSafeEqual)
  const handlePassphraseLogin = async (
    c: Context<{ Bindings: RadarEnv }>,
    ttlSeconds: number
  ) => {
    const rateOk = await enforceRateLimit(c, "radar_auth");
    if (!rateOk) {
      return c.json({ error: "Rate limit exceeded (30 req/60s)" }, 429);
    }

    let rawBody: unknown;
    try {
      rawBody = await c.req.json();
    } catch {
      return c.json({ error: "Invalid JSON payload" }, 400);
    }
    const parsed = AuthRequestSchema.safeParse(rawBody);
    if (!parsed.success) {
      return c.json({ error: "Passphrase required" }, 400);
    }

    const salt = (c.env.RADAR_PASSPHRASE_SALT || "").trim();
    const expectedHash = (c.env.RADAR_PASSPHRASE_HASH || "").trim();
    const jwtSecret = (c.env.RADAR_JWT_SECRET || "").trim();
    if (!salt || !expectedHash || !jwtSecret) {
      return c.json({ error: "Studio auth secrets not configured" }, 503);
    }

    const valid = await verifyPassphrase(parsed.data.passphrase, salt, expectedHash);
    if (!valid) {
      return c.json({ error: "Invalid password" }, 401);
    }

    const token = await signRadarJwt(jwtSecret, "audio-swarm-studio", ttlSeconds);
    return c.json({
      token,
      token_type: "Bearer",
      expires_in_sec: ttlSeconds,
      studio: getStudioCapabilities(c.env),
    });
  };

  app.post("/api/radar/auth", (c) => handlePassphraseLogin(c, JWT_TTL_SECONDS));
  app.post("/api/studio/auth", (c) => {
    const customTtl = Number.parseInt(c.env.STUDIO_JWT_TTL_SEC || "", 10);
    const ttl = Number.isFinite(customTtl) && customTtl >= 3600 ? customTtl : STUDIO_JWT_TTL_SECONDS;
    return handlePassphraseLogin(c, ttl);
  });

  // 4. Hugging Face Webhook (`X-Webhook-Secret` verbatim constant-time verification)
  app.post("/api/radar/webhooks/hf", async (c) => {
    const headerSecret = c.req.header("X-Webhook-Secret");
    const ok = await verifyHuggingFaceWebhookSecret(headerSecret, c.env.HF_WEBHOOK_SECRET);
    if (!ok) {
      return c.json({ error: "Invalid X-Webhook-Secret" }, 401);
    }

    let payload: HuggingFaceWebhookPayload;
    try {
      payload = (await c.req.json()) as HuggingFaceWebhookPayload;
    } catch {
      return c.json({ error: "Invalid JSON webhook payload" }, 400);
    }

    const candidate = parseHuggingFaceWebhookCandidate(payload);
    if (!candidate) {
      return c.json({ accepted: true, ignored: true });
    }

    const nowIso = new Date().toISOString();
    const eventId = `hf-wh-${(await sha256Hex(`${candidate.entity_id}:${nowIso}`)).slice(0, 16)}`;
    await c.env.RADAR_DB.prepare(
      "INSERT OR REPLACE INTO diff_events_5m " +
        "(event_id, tick_utc, severity, category, entity_id, model_name, source_name, summary, delta_json) " +
        "VALUES (?, ?, 'S0_SIGNAL', ?, ?, ?, 'huggingface', ?, ?)"
    )
      .bind(
        eventId,
        nowIso,
        candidate.category_hint || "Full-Song Gen",
        candidate.entity_id,
        candidate.title,
        candidate.summary,
        JSON.stringify({
          webhook: true,
          is_silent_weight: Boolean(candidate.is_silent_weight),
          weight_files: candidate.weight_files ?? [],
        })
      )
      .run();

    if (candidate.is_silent_weight) {
      await c.env.DEEP_DIVE_WORKFLOW.create({
        id: `hf-wh-${(await sha256Hex(`${candidate.entity_id}:${nowIso}`)).slice(0, 18)}`,
        params: {
          entity_id: candidate.entity_id,
          source_url: candidate.source_url,
          title: candidate.title,
          source_name: "huggingface",
          category_hint: candidate.category_hint,
          summary: candidate.summary,
          is_silent_weight: true,
          requested_by: "webhook",
        },
      });
    }

    return c.json({
      accepted: true,
      entity_id: candidate.entity_id,
      is_silent_weight: Boolean(candidate.is_silent_weight),
    });
  });

  // 5. Two-Way Telegram Webhook (immediate 200 OK + ctx.waitUntil processing)
  app.post("/api/radar/telegram", async (c) => {
    const secretHeader = c.req.header("X-Telegram-Bot-Api-Secret-Token");
    const secretOk = await verifyTelegramWebhookSecret(
      secretHeader,
      c.env.TELEGRAM_WEBHOOK_SECRET
    );
    if (!secretOk) {
      return c.json({ error: "Unauthorized Telegram webhook secret" }, 401);
    }

    let update: TelegramUpdate;
    try {
      update = (await c.req.json()) as TelegramUpdate;
    } catch {
      return c.json({ error: "Invalid Telegram update JSON" }, 400);
    }
    if (typeof update.update_id !== "number") {
      return c.json({ error: "Missing update_id" }, 400);
    }

    const chatId = extractChatIdFromUpdate(update);
    const allowedChats = parseAllowedChatIds(c.env.TELEGRAM_ALLOWED_CHAT_IDS);
    if (allowedChats.size > 0 && (!chatId || !allowedChats.has(chatId))) {
      return c.json({ error: "Forbidden chat_id" }, 403);
    }

    const isFresh = await deduplicateTelegramUpdate(c.env.RADAR_DB, update.update_id, chatId);
    if (!isFresh) {
      return c.json({ ok: true, deduplicated: true }, 200);
    }

    const work = processTelegramUpdate(c.env, update, { fetchImpl: deps.fetchImpl });
    let usedWaitUntil = false;
    try {
      if (c.executionCtx && typeof c.executionCtx.waitUntil === "function") {
        c.executionCtx.waitUntil(work);
        usedWaitUntil = true;
      }
    } catch {
      usedWaitUntil = false;
    }
    if (!usedWaitUntil) {
      await work;
    }

    return c.json({ ok: true, accepted: true }, 200);
  });

  // Public read-only Artist DNA catalog (no secrets, D1-free)
  app.get("/api/studio/director/catalog", (c) => handleDirectorCatalog(c));

  // 6. JWT-protected Studio Research Chat, Manual Dive & Zero-Workaround Studio Backend Proxy
  app.use("/api/radar/chat/*", requireRadarJwtMiddleware());
  app.use("/api/radar/dive", requireRadarJwtMiddleware());
  app.use("/api/studio/dispatch", requireRadarJwtMiddleware());
  app.use("/api/studio/runs", requireRadarJwtMiddleware());
  app.use("/api/studio/file", requireRadarJwtMiddleware());
  app.use("/api/studio/drive/*", requireRadarJwtMiddleware());
  app.use("/api/studio/director/config", requireRadarJwtMiddleware());
  app.use("/api/studio/director/brief", requireRadarJwtMiddleware());
  app.use("/api/studio/director/run", requireRadarJwtMiddleware());

  app.post("/api/radar/chat/stream", (c) => handleChatStream(c, { fetchImpl: deps.fetchImpl }));
  app.post("/api/radar/dive", (c) => handleManualDive(c));

  app.post("/api/studio/dispatch", (c) => handleStudioDispatch(c, { fetchImpl: deps.fetchImpl }));
  app.get("/api/studio/runs", (c) => handleStudioRuns(c, { fetchImpl: deps.fetchImpl }));
  app.get("/api/studio/file", (c) => handleStudioFile(c, { fetchImpl: deps.fetchImpl }));
  app.get("/api/studio/drive/files", (c) =>
    handleStudioDriveFiles(c, { fetchImpl: deps.fetchImpl })
  );
  app.get("/api/studio/drive/stream", (c) =>
    handleStudioDriveStream(c, { fetchImpl: deps.fetchImpl })
  );
  app.put("/api/studio/drive/upload", (c) =>
    handleStudioDriveUpload(c, { fetchImpl: deps.fetchImpl })
  );
  app.get("/api/studio/director/config", (c) => handleDirectorGetConfig(c));
  app.put("/api/studio/director/config", (c) => handleDirectorPutConfig(c));
  app.post("/api/studio/director/brief", (c) =>
    handleDirectorBrief(c, { fetchImpl: deps.fetchImpl })
  );
  app.post("/api/studio/director/run", (c) =>
    handleDirectorRunNow(c, { fetchImpl: deps.fetchImpl })
  );

  return app;
}

const app = createRadarApp();

export { RadarDeepDiveWorkflow };

export default {
  fetch: app.fetch,
  async scheduled(
    _controller: ScheduledController,
    env: RadarEnv,
    ctx: ExecutionContext
  ): Promise<void> {
    ctx.waitUntil(
      runRadarCronTick(env).then((summary) => {
        console.log(JSON.stringify({ event: "radar_cron_tick", ...summary }));
      })
    );
    ctx.waitUntil(
      runProducerDirectorTick(env, {
        notifyTelegram: async (text: string) => {
          const chats = parseAllowedChatIds(env.TELEGRAM_ALLOWED_CHAT_IDS);
          for (const chatId of chats) {
            await sendTelegramMessage(env, chatId, text);
          }
        },
      })
        .then((summary) => {
          console.log(JSON.stringify({ event: "producer_director_tick", ...summary }));
        })
        .catch((err) => {
          console.log(
            JSON.stringify({
              event: "producer_director_tick_error",
              error: err instanceof Error ? err.message : String(err),
            })
          );
        })
    );
  },
};
