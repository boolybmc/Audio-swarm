import { describe, expect, it, vi } from "vitest";
import {
  checkAndReserveDailyBudget,
  derivePassphraseHashHex,
  signRadarJwt,
} from "../src/auth_guard";
import { runRadarCronTick } from "../src/cron_radar";
import {
  AUDIO_SWARM_STATIC_RUBRIC_PREFIX,
  buildDeepDiveInteractionRequest,
  estimateTokenCount,
  extractTextFromInteractionSteps,
  parseDossierVerdictFromInteraction,
} from "../src/gemini_rubric";
import { createRadarApp } from "../src/index";
import {
  computeCompositeScore,
  computeGeminiNeonFlexCostUsd,
  evaluateCommercialUpgrade,
} from "../src/leaderboard";
import {
  assertAllowedSourceUrl,
  isWithinArxivWindow,
  pollArxiv,
  pollGitHub,
  pollHuggingFace,
  pollModelScope,
} from "../src/sources";
import {
  encodeCallbackData,
  processTelegramUpdate,
  type TelegramUpdate,
} from "../src/telegram_bot";
import type { DeepDiveWorkflowPayload, DossierVerdict, RadarEnv } from "../src/types";
import { runDeepDiveWorkflowCore } from "../src/workflow_deep_dive";
import type { WorkflowStep } from "cloudflare:workers";
import { MockRadarD1 } from "./mocks/mock_d1";

function createTestEnv(
  db: MockRadarD1,
  overrides: Partial<RadarEnv> = {}
): {
  env: RadarEnv;
  workflowsCreated: Array<{ id?: string; params: DeepDiveWorkflowPayload }>;
} {
  const workflowsCreated: Array<{ id?: string; params: DeepDiveWorkflowPayload }> = [];
  const env: RadarEnv = {
    RADAR_DB: db.asD1(),
    DEEP_DIVE_WORKFLOW: {
      async create(opts) {
        workflowsCreated.push(opts);
        return { id: opts.id || `wf-${workflowsCreated.length}` };
      },
    },
    ALLOWED_ORIGIN: "https://boolybmc.github.io",
    DAILY_BUDGET_CAP_USD: "2.00",
    GITHUB_REPO: "boolybmc/Audio-swarm",
    RADAR_COOLDOWN_DAYS: "7",
    RADAR_PASSPHRASE_SALT: "test-salt-2026",
    RADAR_JWT_SECRET: "super-secret-jwt-signing-key-32bytes-minimum",
    HF_WEBHOOK_SECRET: "hf-webhook-secret-exact-match",
    TELEGRAM_WEBHOOK_SECRET: "tg-secret-token-2026",
    TELEGRAM_BOT_TOKEN: "123456:TEST-BOT-TOKEN",
    TELEGRAM_ALLOWED_CHAT_IDS: "990011,990022",
    GITHUB_TOKEN: "test-github-pat-token",
    GEMINI_API_KEY: "test-gemini-api-key",
    ...overrides,
  };
  return { env, workflowsCreated };
}

function createImmediateStep(): {
  step: WorkflowStep;
  sleeps: Array<{ name: string; duration: string | number }>;
} {
  const sleeps: Array<{ name: string; duration: string | number }> = [];
  const step = {
    async do<T>(_name: string, arg2: unknown, arg3?: () => Promise<T>): Promise<T> {
      const fn = (typeof arg2 === "function" ? arg2 : arg3) as () => Promise<T>;
      return fn();
    },
    async sleep(name: string, duration: string | number): Promise<void> {
      sleeps.push({ name, duration });
    },
    async sleepUntil(): Promise<void> {},
    async waitForEvent<T>(): Promise<{ payload: T; timestamp: Date; type: string }> {
      return { payload: {} as T, timestamp: new Date(), type: "mock" };
    },
  } as unknown as WorkflowStep;
  return { step, sleeps };
}

describe("Audio-swarm 5-Minute Silent-Release Radar Edge Worker", () => {
  it("handles CORS preflight BEFORE auth allowing https://boolybmc.github.io and returns 401 on protected routes without JWT", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("ukg-club-pass", "test-salt-2026");
    const { env } = createTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    // Preflight OPTIONS on JWT-protected route MUST succeed with 204 BEFORE auth middleware
    const preflight = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/chat/stream", {
        method: "OPTIONS",
        headers: {
          Origin: "https://boolybmc.github.io",
          "Access-Control-Request-Method": "POST",
          "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
      }),
      env
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("Access-Control-Allow-Origin")).toBe("https://boolybmc.github.io");

    // Custom domain origin (https://boolyaudio.com) also passes CORS preflight when configured
    const { env: customOriginEnv } = createTestEnv(db, {
      RADAR_PASSPHRASE_HASH: passHash,
      ALLOWED_ORIGIN: "https://boolyaudio.com,https://www.boolyaudio.com,https://boolybmc.github.io",
    });
    const customPreflight = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/radar/chat/stream", {
        method: "OPTIONS",
        headers: {
          Origin: "https://boolyaudio.com",
          "Access-Control-Request-Method": "POST",
          "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
      }),
      customOriginEnv
    );
    expect(customPreflight.status).toBe(204);
    expect(customPreflight.headers.get("Access-Control-Allow-Origin")).toBe("https://boolyaudio.com");

    // Missing JWT on protected route MUST return 401
    const unauth = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/dive", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: "archimickey/SubRoformer" }),
      }),
      env
    );
    expect(unauth.status).toBe(401);

    // Invalid passphrase returns 401
    const badAuth = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "wrong-password" }),
      }),
      env
    );
    expect(badAuth.status).toBe(401);

    // Valid passphrase via PBKDF2 + timingSafeEqual issues 7-day HS256 JWT
    const goodAuth = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "ukg-club-pass" }),
      }),
      env
    );
    expect(goodAuth.status).toBe(200);
    const authJson = (await goodAuth.json()) as { token: string; expires_in_sec: number };
    expect(authJson.expires_in_sec).toBe(7 * 86400);
    expect(authJson.token.split(".")).toHaveLength(3);

    // Authenticated POST /api/radar/dive succeeds with 202
    const authedDive = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/dive", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${authJson.token}`,
        },
        body: JSON.stringify({ target: "https://huggingface.co/archimickey/SubRoformer" }),
      }),
      env
    );
    expect(authedDive.status).toBe(202);

    // Read routes strictly query D1 ONLY (zero Neon wakeups)
    const healthRes = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/health"),
      env
    );
    expect(healthRes.status).toBe(200);
    const healthBody = (await healthRes.json()) as { neon_queried: boolean; read_plane: string };
    expect(healthBody.neon_queried).toBe(false);
    expect(healthBody.read_plane).toBe("cloudflare_d1_only");
  });

  it("enforces the $2.00/day kill switch and exits RadarDeepDiveWorkflow cleanly as DEFERRED_TO_ANTIGRAVITY", async () => {
    const db = new MockRadarD1();
    const dayUtc = "2026-12-21";
    db.dailySpend.set(dayUtc, {
      day_utc: dayUtc,
      spent_usd: 1.95,
      reserved_usd: 0.0,
      hard_cap_usd: 2.0,
      deep_dive_count: 19,
      deferred_count: 0,
      updated_utc: "2026-12-21T05:00:00Z",
    });

    const res = await checkAndReserveDailyBudget(db.asD1(), 0.09, {
      dayUtc,
      hardCapUsd: 2.0,
      nowIso: "2026-12-21T06:00:00Z",
    });
    expect(res.allowed).toBe(false);
    expect(res.status).toBe("DEFERRED_TO_ANTIGRAVITY");
    expect(db.dailySpend.get(dayUtc)?.deferred_count).toBe(1);

    const { env } = createTestEnv(db);
    const { step } = createImmediateStep();
    const fetchSpy = vi.fn();

    const wfRes = await runDeepDiveWorkflowCore(
      env,
      {
        entity_id: "hf:archimickey/SubRoformer",
        source_url: "https://huggingface.co/archimickey/SubRoformer",
        title: "SubRoformer",
        source_name: "huggingface",
      },
      step,
      {
        fetchImpl: fetchSpy as unknown as typeof fetch,
        nowFn: () => new Date("2026-12-21T06:05:00Z"),
      }
    );
    expect(wfRes.status).toBe("DEFERRED_TO_ANTIGRAVITY");
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("drops future HF timestamps, skips 401 without retry, flags HF_SILENT_WEIGHT, and verifies HF webhook secret", async () => {
    const now = new Date("2026-12-21T06:00:00Z");
    let callCount = 0;
    const mockFetch: typeof fetch = async (input) => {
      callCount += 1;
      const url = String(input);
      if (url.includes("filter=audio-to-audio")) {
        return new Response("Unauthorized gated", { status: 401 });
      }
      return new Response(
        JSON.stringify([
          {
            id: "spoof/future-model",
            lastModified: "2027-01-01T00:00:00Z", // Future spoofed timestamp -> MUST drop
            likes: 2,
            siblings: [{ rfilename: "model.safetensors" }],
          },
          {
            id: "HirCoir/piper-checkpoint-es-mx-sol",
            author: "HirCoir",
            lastModified: "2026-12-21T05:56:00Z",
            likes: 0,
            siblings: [{ rfilename: "model.ckpt" }],
            tags: ["text-to-audio", "piper"],
          },
          {
            id: "ArthurYeghinyan/speecht5-tts-armenian",
            author: "ArthurYeghinyan",
            lastModified: "2026-12-21T05:57:00Z",
            likes: 1,
            siblings: [{ rfilename: "model.safetensors" }],
            tags: ["text-to-speech", "speecht5"],
          },
          {
            id: "archimickey/SubRoformer-v2",
            author: "archimickey",
            lastModified: "2026-12-21T05:55:00Z",
            likes: 12, // < 50 likes + .safetensors -> HF_SILENT_WEIGHT
            siblings: [{ rfilename: "subroformer_48k.safetensors" }],
            tags: ["audio-to-audio", "source-separation"],
          },
        ]),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const result = await pollHuggingFace({ hfToken: "hf_test", now, fetchImpl: mockFetch });
    expect(callCount).toBe(2); // 1 per filter, zero retry on 401
    expect(result.candidates).toHaveLength(1);
    expect(result.candidates[0]?.entity_id).toBe("hf:archimickey/SubRoformer-v2");
    expect(result.candidates[0]?.is_silent_weight).toBe(true);
    expect(result.candidates[0]?.summary).toContain("[HF_SILENT_WEIGHT]");

    // Verify HF Webhook route requires exact X-Webhook-Secret
    const db = new MockRadarD1();
    const { env, workflowsCreated } = createTestEnv(db);
    const app = createRadarApp();

    const badWh = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/webhooks/hf", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Webhook-Secret": "wrong-secret" },
        body: JSON.stringify({ repo: { name: "org/test" } }),
      }),
      env
    );
    expect(badWh.status).toBe(401);

    const goodWh = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/webhooks/hf", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Webhook-Secret": "hf-webhook-secret-exact-match",
        },
        body: JSON.stringify({
          event: { action: "update" },
          repo: { name: "archimickey/SubRoformer-48k" },
          updatedFiles: [{ path: "weights.safetensors" }],
        }),
      }),
      env
    );
    expect(goodWh.status).toBe(200);
    expect(workflowsCreated).toHaveLength(1);
  });

  it("sends BOTH If-None-Match & If-Modified-Since to GitHub and performs ZERO D1 writes on 304 Not Modified", async () => {
    const now = new Date("2026-12-21T06:00:00Z");
    const observedHeaders: Array<{ etag: string | null; ims: string | null }> = [];
    const mockFetch: typeof fetch = async (_input, init) => {
      const hdrs = new Headers(init?.headers);
      observedHeaders.push({
        etag: hdrs.get("If-None-Match"),
        ims: hdrs.get("If-Modified-Since"),
      });
      return new Response(null, { status: 304 });
    };

    const cursor = {
      source_name: "github",
      cursor_value: "2026-12-21T05:55:00Z",
      etag: "",
      last_modified: "Mon, 21 Dec 2026 05:55:00 GMT",
      last_polled_utc: "2026-12-21T05:55:00Z",
      last_success_utc: "2026-12-21T05:55:00Z",
      consecutive_errors: 0,
      backoff_until_utc: "",
      metadata_json: JSON.stringify({
        repos: {
          "archimickey/SubRoformer": {
            etag: 'W/"abc123"',
            last_modified: "Mon, 21 Dec 2026 05:55:00 GMT",
            latest_tag: "v1.0.0",
          },
        },
        last_search_utc: "2026-12-21T05:56:00Z", // < 15 min ago -> skip search
      }),
    };

    const pollRes = await pollGitHub({
      githubToken: "gh-test",
      repos: ["archimickey/SubRoformer"],
      cursor,
      now,
      fetchImpl: mockFetch,
    });

    expect(observedHeaders).toHaveLength(1);
    expect(observedHeaders[0]?.etag).toBe('W/"abc123"');
    expect(observedHeaders[0]?.ims).toBe("Mon, 21 Dec 2026 05:55:00 GMT");
    expect(pollRes.changed).toBe(false);
    expect(pollRes.next_cursor).toBeUndefined();
    expect(pollRes.candidates).toHaveLength(0);
  });

  it("gates arXiv polling strictly to 19:55-21:00 US Eastern (Sun-Thu) and requires GitHub/HF code links", async () => {
    // 2026-12-21 is Monday; 20:15 EST = 2026-12-22T01:15:00Z (inside window)
    const insideWindow = new Date("2026-12-22T01:15:00Z");
    // 2026-12-21 14:00 EST = 2026-12-21T19:00:00Z (outside window)
    const outsideHour = new Date("2026-12-21T19:00:00Z");
    // 2026-12-18 is Friday; 20:15 EST = 2026-12-19T01:15:00Z (Fri excluded)
    const fridayNight = new Date("2026-12-19T01:15:00Z");

    expect(isWithinArxivWindow(insideWindow)).toBe(true);
    expect(isWithinArxivWindow(outsideHour)).toBe(false);
    expect(isWithinArxivWindow(fridayNight)).toBe(false);

    const fetchSpy = vi.fn();
    const skipped = await pollArxiv({ now: outsideHour, fetchImpl: fetchSpy as unknown as typeof fetch });
    expect(skipped.skipped_reason).toBe("outside_arxiv_eastern_window");
    expect(fetchSpy).not.toHaveBeenCalled();

    const atomXml = `<?xml version="1.0" encoding="UTF-8"?>
      <feed>
        <entry>
          <id>http://arxiv.org/abs/2612.00001v1</id>
          <title>No-Code Audio Theory Paper</title>
          <summary>Pure theory with no repository URL.</summary>
          <published>2026-12-22T01:00:00Z</published>
          <author><name>Jane Doe</name></author>
        </entry>
        <entry>
          <id>http://arxiv.org/abs/2612.00002v1</id>
          <title>SubRoformer 48k Single-Pass Stem Separation</title>
          <summary>Weights released at https://huggingface.co/archimickey/SubRoformer for 48kHz stems.</summary>
          <published>2026-12-22T01:05:00Z</published>
          <author><name>Archimickey</name></author>
        </entry>
      </feed>`;

    const polled = await pollArxiv({
      now: insideWindow,
      fetchImpl: async () => new Response(atomXml, { status: 200 }),
    });
    expect(polled.candidates).toHaveLength(1);
    expect(polled.candidates[0]?.entity_id).toBe("arxiv:2612.00002");
    expect(polled.candidates[0]?.repo_url).toBe("https://huggingface.co/archimickey/SubRoformer");
  });

  it("uses Criterion (never SingleCriterion) on ModelScope and blocks all direct reddit.com scrapes", async () => {
    let capturedMethod = "";
    let capturedBody = "";
    await pollModelScope({
      now: new Date("2026-12-21T06:00:00Z"),
      fetchImpl: async (_url, init) => {
        capturedMethod = String(init?.method || "");
        capturedBody = String(init?.body || "");
        return new Response(JSON.stringify({ Data: { Model: { Models: [] } } }), { status: 200 });
      },
    });
    expect(capturedMethod).toBe("PUT");
    expect(capturedBody).toContain('"SortBy":"GmtModified"');
    expect(capturedBody).toContain('"Criterion"');
    expect(capturedBody).not.toContain("SingleCriterion");

    expect(() => assertAllowedSourceUrl("https://www.reddit.com/r/MachineLearning/")).toThrow(
      /reddit/i
    );
    expect(() => assertAllowedSourceUrl("https://old.reddit.com/r/LocalLLaMA")).toThrow(/reddit/i);
  });

  it("enforces >=4096-token static prefix, zero temperature/top_p/cachedContents, strict steps extraction, Flex 503 backoff, and exact Flex cost math", async () => {
    expect(estimateTokenCount(AUDIO_SWARM_STATIC_RUBRIC_PREFIX)).toBeGreaterThanOrEqual(4096);

    const reqPayload = buildDeepDiveInteractionRequest({
      entity_id: "hf:barry-mir/stemfx",
      source_url: "https://huggingface.co/barry-mir/stemfx",
      title: "StemFX + MultiAFx",
      source_name: "huggingface",
      is_silent_weight: true,
    });
    const reqJson = JSON.stringify(reqPayload);
    expect(reqPayload.model).toBe("gemini-4-neon");
    expect(reqPayload.service_tier).toBe("flex");
    expect(reqPayload.background).toBe(true);
    expect(reqPayload.generation_config.thinking_level).toBe("xhigh");
    expect(reqPayload.generation_config.max_output_tokens).toBe(65536);
    expect(reqJson).not.toContain('"temperature"');
    expect(reqJson).not.toContain('"top_p"');
    expect(reqJson).not.toContain('"top_k"');
    expect(reqJson).not.toContain('"cachedContents"');

    // Strict steps extraction: legacy `outputs` MUST be ignored
    expect(
      extractTextFromInteractionSteps({
        status: "completed",
        outputs: [{ type: "text", text: '{"should":"ignore"}' }],
      })
    ).toBeNull();
    expect(() =>
      parseDossierVerdictFromInteraction({
        status: "completed",
        outputs: [{ type: "text", text: '{"should":"ignore"}' }],
      })
    ).toThrow(/steps/i);

    // Exact Flex cost math: $1.50 fresh in / $0.075 cached in / $7.50 out+thinking per 1M
    const cost = computeGeminiNeonFlexCostUsd({
      freshInputTokens: 1_000_000,
      cachedInputTokens: 1_000_000,
      outputTokens: 500_000,
      thinkingTokens: 500_000,
    });
    expect(cost).toBeCloseTo(1.5 + 0.075 + 7.5, 6);

    // End-to-end RadarDeepDiveWorkflow: Flex 503 submit retry (still flex!), poll sleep 20s, parse steps, Neon write
    const db = new MockRadarD1();
    const { env } = createTestEnv(db, {
      RADAR_NEON_DATABASE_URL: "postgres://user:pass@ep-radar.neon.tech/neondb",
    });
    const { step, sleeps } = createImmediateStep();

    // Seed category incumbent
    db.leaderboardLive.set("gh:sergree/matchering", {
      entity_id: "gh:sergree/matchering",
      category: "Mix / Master",
      rank_current: 1,
      rank_prev: 1,
      rank_delta: 0,
      model_name: "Matchering 2.0",
      org_or_author: "sergree",
      source_url: "https://github.com/sergree/matchering",
      repo_url: "https://github.com/sergree/matchering",
      license: "MIT",
      is_noncommercial: 0,
      commercial_allowed: 1,
      upgrade_triggered: 0,
      is_incumbent: 1,
      is_silent_weight: 0,
      status_badge: "INCUMBENT",
      quality_score: 86.5,
      l4_fit_score: 96.0,
      license_score: 82.0,
      velocity_score: 74.0,
      composite_score: 86.1,
      delta_vs_incumbent: 0,
      vram_gb: 0,
      sample_rate_hz: 48000,
      dataset_license_notice: "",
      summary: "Incumbent",
      updated_utc: "2026-12-20T00:00:00Z",
    });

    const verdict: DossierVerdict = {
      entity_id: "hf:barry-mir/stemfx",
      model_name: "StemFX + MultiAFx",
      org_or_author: "barry-mir",
      category: "Mix / Master",
      source_url: "https://huggingface.co/barry-mir/stemfx",
      repo_url: "https://github.com/barry-mir/stemfx",
      license: "Apache-2.0",
      is_noncommercial: false,
      dataset_license_notice: "",
      quality_score: 93.5,
      l4_fit_score: 95.0,
      license_score: 96.0,
      velocity_score: 90.0,
      vram_gb: 3.2,
      sample_rate_hz: 48000,
      audio_swarm_fit_summary: "Per-stem mixing FX chain transfer across 4 club stems.",
      benchmark_evidence: ["48 kHz stereo", "Apache-2.0", "<4 GB VRAM"],
      integration_risks: ["Requires bass width clamped to 0.0 mono"],
      recommended_action: "UPGRADE_NOW",
    };

    let submitAttempts = 0;
    let pollAttempts = 0;
    const submittedTiers: string[] = [];
    const neonCalls: string[] = [];

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.includes("/v1beta/interactions") && init?.method === "POST") {
        submitAttempts += 1;
        const parsed = JSON.parse(String(init.body)) as { service_tier?: string };
        submittedTiers.push(String(parsed.service_tier));
        if (submitAttempts === 1) {
          return new Response("Flex capacity busy", { status: 503 });
        }
        return new Response(JSON.stringify({ id: "int-flex-999", status: "in_progress" }), {
          status: 200,
        });
      }
      if (url.includes("/v1beta/interactions/int-flex-999")) {
        pollAttempts += 1;
        if (pollAttempts === 1) {
          return new Response(JSON.stringify({ id: "int-flex-999", status: "in_progress" }), {
            status: 200,
          });
        }
        return new Response(
          JSON.stringify({
            id: "int-flex-999",
            status: "completed",
            steps: [
              { type: "thought", content: [{ type: "thought", text: "Evaluating StemFX..." }] },
              {
                type: "model_output",
                content: [{ type: "text", text: JSON.stringify(verdict) }],
              },
            ],
            usage: {
              total_input_tokens: 5000,
              cached_tokens: 4500,
              output_tokens: 1200,
              thinking_tokens: 4000,
            },
          }),
          { status: 200 }
        );
      }
      if (url.includes("api.telegram.org")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    };

    const mockNeonFactory = ((dsn: string) => {
      return async (strings: TemplateStringsArray) => {
        neonCalls.push(`${dsn}:${strings[0]?.trim().slice(0, 30)}`);
        return [];
      };
    }) as unknown as typeof import("@neondatabase/serverless").neon;

    const result = await runDeepDiveWorkflowCore(
      env,
      {
        entity_id: "hf:barry-mir/stemfx",
        source_url: "https://huggingface.co/barry-mir/stemfx",
        title: "StemFX + MultiAFx",
        source_name: "huggingface",
        is_silent_weight: true,
      },
      step,
      {
        fetchImpl: mockFetch,
        neonClientFactory: mockNeonFactory,
        nowFn: () => new Date("2026-12-21T06:10:00Z"),
      }
    );

    expect(submittedTiers).toEqual(["flex", "flex"]); // NEVER upgraded to standard
    expect(sleeps.some((s) => s.name === "wait-xhigh" && s.duration === "20 seconds")).toBe(true);
    expect(result.status).toBe("COMPLETED");
    expect(result.severity).toBe("S3_UPGRADE_TRIGGER");
    expect(result.status_badge).toBe("UPGRADE_TRIGGER");
    expect(neonCalls).toHaveLength(1);
    expect(db.leaderboardLive.get("hf:barry-mir/stemfx")?.rank_current).toBe(1);
  });

  it("strictly blocks CC-BY-NC models from triggering commercial S3_UPGRADE_TRIGGER", () => {
    const composite = computeCompositeScore({
      quality_score: 96,
      l4_fit_score: 88,
      license_score: 90, // Even if a model claimed high license score, CC-BY-NC string blocks it!
      velocity_score: 95,
    });
    const evalNc = evaluateCommercialUpgrade({
      compositeScore: composite,
      incumbentComposite: 85.5,
      license: "CC-BY-NC-4.0",
      licenseScore: 90,
      l4FitScore: 88,
    });
    expect(evalNc.commercialAllowed).toBe(false);
    expect(evalNc.upgradeTriggered).toBe(false);
    expect(evalNc.statusBadge).toBe("PRIVATE_DJ_PREP_ONLY");
    expect(evalNc.severity).not.toBe("S3_UPGRADE_TRIGGER");
  });

  it("verifies Telegram secret, ALLOWED_CHAT_IDS, update_id dedupe, <=64B callback_data, and pr:<id> GitHub issue creation", async () => {
    // 1. Callback data strictly <= 64 UTF-8 bytes even for very long multi-byte IDs
    const longId = "hf:very-long-organization-name/super-long-audio-model-checkpoint-name-2026-🎧-🔥";
    const encoded = encodeCallbackData("dive", longId);
    expect(new TextEncoder().encode(encoded).byteLength).toBeLessThanOrEqual(64);
    expect(encoded.startsWith("dive:")).toBe(true);

    // 2. Webhook secret + ALLOWED_CHAT_IDS + update_id dedupe
    const db = new MockRadarD1();
    const { env } = createTestEnv(db);
    const tgSent: string[] = [];
    const ghIssues: Array<{ url: string; body: string }> = [];

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.includes("api.telegram.org")) {
        tgSent.push(String(init?.body || ""));
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.includes("api.github.com/repos/boolybmc/Audio-swarm/issues")) {
        ghIssues.push({ url, body: String(init?.body || "") });
        return new Response(
          JSON.stringify({ html_url: "https://github.com/boolybmc/Audio-swarm/issues/42" }),
          { status: 201 }
        );
      }
      return new Response("Not Found", { status: 404 });
    };

    const app = createRadarApp({ fetchImpl: mockFetch });

    // Wrong secret -> 401
    const badSec = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/telegram", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Telegram-Bot-Api-Secret-Token": "wrong-tg-secret",
        },
        body: JSON.stringify({ update_id: 1001, message: { chat: { id: 990011 }, text: "/budget" } }),
      }),
      env
    );
    expect(badSec.status).toBe(401);

    // Disallowed chat_id -> 403
    const badChat = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/telegram", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Telegram-Bot-Api-Secret-Token": "tg-secret-token-2026",
        },
        body: JSON.stringify({ update_id: 1002, message: { chat: { id: 777777 }, text: "/budget" } }),
      }),
      env
    );
    expect(badChat.status).toBe(403);

    // Valid update -> 200 OK, duplicate update_id -> deduplicated without re-sending
    const validUpdate: TelegramUpdate = {
      update_id: 1003,
      message: { chat: { id: 990011 }, text: "/budget" },
    };
    const first = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/telegram", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Telegram-Bot-Api-Secret-Token": "tg-secret-token-2026",
        },
        body: JSON.stringify(validUpdate),
      }),
      env
    );
    expect(first.status).toBe(200);
    expect(tgSent).toHaveLength(1);

    const dup = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/telegram", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Telegram-Bot-Api-Secret-Token": "tg-secret-token-2026",
        },
        body: JSON.stringify(validUpdate),
      }),
      env
    );
    expect(dup.status).toBe(200);
    const dupJson = (await dup.json()) as { deduplicated?: boolean };
    expect(dupJson.deduplicated).toBe(true);
    expect(tgSent).toHaveLength(1);

    // 3. `pr:<id>` callback creates GitHub Upgrade Issue for commercial candidate, blocks CC-BY-NC
    db.leaderboardLive.set("hf:archimickey/SubRoformer", {
      entity_id: "hf:archimickey/SubRoformer",
      category: "Stem Sep",
      rank_current: 1,
      rank_prev: 2,
      rank_delta: 1,
      model_name: "SubRoformer 48k",
      org_or_author: "archimickey",
      source_url: "https://huggingface.co/archimickey/SubRoformer",
      repo_url: "https://github.com/archimickey/SubRoformer",
      license: "MIT",
      is_noncommercial: 0,
      commercial_allowed: 1,
      upgrade_triggered: 1,
      is_incumbent: 0,
      is_silent_weight: 1,
      status_badge: "UPGRADE_TRIGGER",
      quality_score: 94.5,
      l4_fit_score: 93.0,
      license_score: 84.0,
      velocity_score: 92.0,
      composite_score: 91.65,
      delta_vs_incumbent: 6.15,
      vram_gb: 7.5,
      sample_rate_hz: 48000,
      dataset_license_notice: "MUSDB18-HQ upstream notice",
      summary: "Single-pass 48k 4-stem sep",
      updated_utc: "2026-12-21T06:00:00Z",
    });

    const prRes = await processTelegramUpdate(
      env,
      {
        update_id: 1004,
        callback_query: {
          id: "cb-1",
          data: encodeCallbackData("pr", "hf:archimickey/SubRoformer"),
          message: { chat: { id: 990011 } },
        },
      },
      { fetchImpl: mockFetch }
    );
    expect(prRes).toBe("callback_pr_created");
    expect(ghIssues).toHaveLength(1);
    expect(ghIssues[0]?.body).toContain("SubRoformer 48k");
  });

  it("isolates failing sources in cron_radar, dedupes via content_sha256, respects 7-day cooldown, and supports JWT SSE chat", async () => {
    const db = new MockRadarD1();
    const { env, workflowsCreated } = createTestEnv(db, { GEMINI_API_KEY: "" });
    const now = new Date("2026-12-21T06:00:00Z");

    const cronFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.includes("huggingface.co/api/models") && url.includes("text-to-audio")) {
        return new Response(
          JSON.stringify([
            {
              id: "newlab/club-roformer-48k",
              author: "newlab",
              lastModified: "2026-12-21T05:58:00Z",
              likes: 4,
              siblings: [{ rfilename: "model.safetensors" }],
              tags: ["source-separation"],
            },
          ]),
          { status: 200 }
        );
      }
      if (url.includes("hn.algolia.com")) {
        throw new Error("Simulated HN outage");
      }
      return new Response(JSON.stringify([]), { status: 200 });
    };

    const tick1 = await runRadarCronTick(env, { fetchImpl: cronFetch, now });
    expect(tick1.sources_errored.some((e) => e.source === "hn_algolia")).toBe(true);
    expect(tick1.new_candidates).toBe(1);
    expect(tick1.s0_diffs_written).toBe(1);
    expect(tick1.workflows_triggered).toEqual(["hf:newlab/club-roformer-48k"]);
    expect(workflowsCreated).toHaveLength(1);

    // Second tick 5 minutes later with identical candidate -> SHA-256 dedupe -> zero new workflows
    const tick2 = await runRadarCronTick(env, {
      fetchImpl: cronFetch,
      now: new Date("2026-12-21T06:05:00Z"),
    });
    expect(tick2.zero_delta_tick).toBe(true);
    expect(workflowsCreated).toHaveLength(1);

    // Verify JWT-protected SSE Research Chat xhigh mode queues workflow cleanly
    const jwt = await signRadarJwt(env.RADAR_JWT_SECRET!, "audio-swarm-studio");
    const app = createRadarApp();
    const sseRes = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${jwt}`,
        },
        body: JSON.stringify({
          message: "Audit archimickey/SubRoformer for UKG 48kHz stems",
          mode: "xhigh",
          url: "https://huggingface.co/archimickey/SubRoformer",
        }),
      }),
      env
    );
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("Content-Type")).toContain("text/event-stream");
    const sseBody = await sseRes.text();
    expect(sseBody).toContain("event: meta");
    expect(sseBody).toContain("event: done");
    expect(workflowsCreated).toHaveLength(2);
  });

  it("falls back cleanly from gemini-4-neon to gemini-3.5-flash when a Free-Tier key returns HTTP 429", async () => {
    const db = new MockRadarD1();
    const { env } = createTestEnv(db);
    const jwt = await signRadarJwt(env.RADAR_JWT_SECRET!, "audio-swarm-studio");
    const requestedModels: string[] = [];

    const mockFetch: typeof fetch = async (_input, init) => {
      const payload = JSON.parse(String(init?.body || "{}")) as { model?: string };
      requestedModels.push(payload.model || "");
      if (payload.model === "gemini-4-neon") {
        return new Response(
          JSON.stringify({
            error: {
              message: "Rate limit exceeded for model gemini-4-neon (limit: 0 input tokens per minute on Free Tier).",
            },
          }),
          { status: 429 }
        );
      }
      return new Response(
        JSON.stringify({
          id: "v1_free_tier_fallback_1",
          status: "completed",
          steps: [
            {
              type: "model_output",
              content: [{ type: "text", text: "SubRoformer 48k is #1 in Stem Sep (MIT, 48 kHz single-pass)." }],
            },
          ],
        }),
        { status: 200 }
      );
    };

    const app = createRadarApp({ fetchImpl: mockFetch });
    const res = await app.fetch(
      new Request("https://radar.example.workers.dev/api/radar/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${jwt}`,
        },
        body: JSON.stringify({
          message: "Top commercial stem separator?",
          mode: "high",
        }),
      }),
      env
    );
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(requestedModels).toEqual(["gemini-4-neon", "gemini-3.5-flash"]);
    expect(body).toContain('"model":"gemini-3.5-flash"');
    expect(body).toContain("SubRoformer 48k is #1 in Stem Sep");
  });
});
