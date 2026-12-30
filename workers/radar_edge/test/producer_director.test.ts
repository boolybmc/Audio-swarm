import { afterEach, describe, expect, it, vi } from "vitest";
import { derivePassphraseHashHex } from "../src/auth_guard";
import { createRadarApp } from "../src/index";
import {
  ARTIST_DNA_CATALOG,
  generateDirectorBrief,
  runProducerDirectorTick,
  saveDirectorConfig,
} from "../src/producer_director";
import { processTelegramUpdate } from "../src/telegram_bot";
import type { DeepDiveWorkflowPayload, RadarEnv } from "../src/types";
import { MockRadarD1 } from "./mocks/mock_d1";

function createDirectorTestEnv(
  db: MockRadarD1,
  overrides: Partial<RadarEnv> = {}
): RadarEnv {
  const workflowsCreated: Array<{ id?: string; params: DeepDiveWorkflowPayload }> = [];
  return {
    RADAR_DB: db.asD1(),
    DEEP_DIVE_WORKFLOW: {
      async create(opts) {
        workflowsCreated.push(opts);
        return { id: opts.id || `wf-${workflowsCreated.length}` };
      },
    },
    ALLOWED_ORIGIN: "https://boolyaudio.com,https://boolybmc.github.io",
    DAILY_BUDGET_CAP_USD: "2.00",
    GITHUB_REPO: "boolybmc/Audio-swarm",
    RADAR_PASSPHRASE_SALT: "director-salt-2026",
    RADAR_JWT_SECRET: "director-jwt-secret-at-least-32-bytes-long",
    GITHUB_TOKEN: "gh-director-token-placeholder",
    TELEGRAM_BOT_TOKEN: "tg-bot-token-placeholder",
    TELEGRAM_ALLOWED_CHAT_IDS: "777001",
    ...overrides,
  };
}

async function loginStudioJwt(app: ReturnType<typeof createRadarApp>, env: RadarEnv): Promise<string> {
  const res = await app.fetch(
    new Request("https://radar.boolyaudio.com/api/studio/auth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passphrase: "director-pass-2026" }),
    }),
    env
  );
  expect(res.status).toBe(200);
  const body = (await res.json()) as { token: string };
  return body.token;
}

describe("Autonomous Producer Director — Edge API, Continuous Scheduler & Telegram", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("serves public UKG/House Artist DNA catalog and enforces JWT on config/brief/run", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("director-pass-2026", "director-salt-2026");
    const env = createDirectorTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    const catRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/director/catalog"),
      env
    );
    expect(catRes.status).toBe(200);
    const catBody = (await catRes.json()) as {
      artists: Array<{ id: string; genre: string }>;
      originality_twists: unknown[];
    };
    expect(catBody.artists.length).toBeGreaterThanOrEqual(24);
    expect(catBody.originality_twists.length).toBeGreaterThanOrEqual(8);

    // Unauthenticated config/brief/run rejected with 401
    expect(
      (
        await app.fetch(
          new Request("https://radar.boolyaudio.com/api/studio/director/config"),
          env
        )
      ).status
    ).toBe(401);
    expect(
      (
        await app.fetch(
          new Request("https://radar.boolyaudio.com/api/studio/director/brief", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target_genre: "uk_garage" }),
          }),
          env
        )
      ).status
    ).toBe(401);
    expect(
      (
        await app.fetch(
          new Request("https://radar.boolyaudio.com/api/studio/director/run", {
            method: "POST",
          }),
          env
        )
      ).status
    ).toBe(401);
  });

  it("strips all artist names from generated Describe Your Track & SCAPs prompts even if Gemini echoes them", async () => {
    const mockFetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  {
                    text: "Sammy Virji meets Overmono in a 134 BPM shuffled 2-step UK garage white-label roller with warm analog sub-bass, ghost rimshots, chopped vocal hooks, and a bold Drop 2 bass switch.",
                  },
                ],
              },
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }) as unknown as typeof fetch;

    const brief = await generateDirectorBrief(
      {
        target_genre: "uk_garage",
        artists: ["sammy_virji", "overmono"],
        vocal_style: "chopped_ukg",
        use_gemini: true,
      },
      { GEMINI_API_KEY: "test-gemini-key" },
      { fetchImpl: mockFetch }
    );

    expect(brief.llm_elevated).toBe(true);
    expect(brief.engine).toBe("ace_step_15_xl_sft");
    expect(brief.club_humanizer).toBe(true);
    expect(brief.club_humanize_stems).toBe(true);
    expect(brief.dj_extended_mix).toBe(true);
    for (const artist of ARTIST_DNA_CATALOG) {
      expect(brief.describe_your_track_prompt.toLowerCase()).not.toContain(
        artist.name.toLowerCase()
      );
      expect(brief.scaps_prompt.toLowerCase()).not.toContain(artist.name.toLowerCase());
    }
    expect(brief.scaps_prompt).toContain("[GLOBAL_METADATA]");
    expect(brief.scaps_prompt).toContain("[VOCAL_DETAILS]");
    expect(brief.scaps_prompt).toContain("[SECTION_ARRANGEMENT_EVOLUTION]");
  });

  it("persists D1 config via PUT /config and dispatches audio-swarm-director via POST /run", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("director-pass-2026", "director-salt-2026");
    const env = createDirectorTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });

    const capturedPayloads: Array<{ url: string; body: Record<string, unknown> }> = [];
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      capturedPayloads.push({
        url,
        body: init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {},
      });
      return new Response(null, { status: 204 });
    }) as unknown as typeof fetch;

    const app = createRadarApp({ fetchImpl: mockFetch });
    const jwt = await loginStudioJwt(app, env);

    const putRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/director/config", {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${jwt}`,
        },
        body: JSON.stringify({
          enabled: true,
          mode: "originals_only",
          cadence_hours: 4,
          genres: ["uk_garage", "speed_garage"],
          favorite_artists: ["sammy_virji", "silva_bumpa", "chris_lake"],
          daily_budget_cap_usd: 2.5,
          session_budget_cap_usd: 1.0,
          vocal_mode: "micro_chops",
          melodic_density: "percussive_raw",
          rights_attestation_confirmed: true,
        }),
      }),
      env
    );
    expect(putRes.status).toBe(200);
    const putBody = (await putRes.json()) as {
      config: {
        enabled: boolean;
        cadence_hours: number;
        vocal_mode: string;
        melodic_density: string;
      };
    };
    expect(putBody.config.enabled).toBe(true);
    expect(putBody.config.cadence_hours).toBe(4);
    expect(putBody.config.vocal_mode).toBe("micro_chops");
    expect(putBody.config.melodic_density).toBe("percussive_raw");

    const runRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/director/run", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${jwt}`,
        },
        body: JSON.stringify({ requested_artists: ["sammy_virji", "overmono"] }),
      }),
      env
    );
    expect(runRes.status).toBe(202);
    const runBody = (await runRes.json()) as {
      ok: boolean;
      event_type: string;
      config: { total_sessions_dispatched: number; today_spent_usd: number };
    };
    expect(runBody.ok).toBe(true);
    expect(runBody.event_type).toBe("audio-swarm-director");
    expect(runBody.config.total_sessions_dispatched).toBe(1);
    expect(runBody.config.today_spent_usd).toBe(1.0);

    expect(capturedPayloads).toHaveLength(1);
    expect(capturedPayloads[0].url).toContain("/repos/boolybmc/Audio-swarm/dispatches");
    expect(capturedPayloads[0].body.event_type).toBe("audio-swarm-director");
    const cp = capturedPayloads[0].body.client_payload as Record<string, Record<string, string>>;
    expect(Object.keys(cp)).toEqual(["job"]);
    expect(cp.job.vocal_mode).toBe("micro_chops");
    expect(cp.job.melodic_density).toBe("percussive_raw");
  });

  it("enforces all 5 continuous cron gates: disabled, cadence, daily budget, overlap lock, and clean dispatch", async () => {
    const db = new MockRadarD1();
    const env = createDirectorTestEnv(db);
    const now = new Date("2026-12-29T18:00:00Z");

    // 1. Disabled by default
    const tick1 = await runProducerDirectorTick(env, { nowDate: now });
    expect(tick1.action).toBe("skipped_disabled");

    // 2. Enabled without rights -> blocked
    await saveDirectorConfig(db.asD1(), { enabled: true, rights_attestation_confirmed: false }, now);
    const tick2 = await runProducerDirectorTick(env, { nowDate: now });
    expect(tick2.action).toBe("skipped_rights_unconfirmed");

    // 3. Enabled + rights, but active GitHub Actions run -> overlap lock skips
    await saveDirectorConfig(
      db.asD1(),
      {
        enabled: true,
        rights_attestation_confirmed: true,
        cadence_hours: 6,
        session_budget_cap_usd: 1.0,
        daily_budget_cap_usd: 2.0,
      },
      now
    );
    const activeRunFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/actions/workflows/autopilot_session.yml/runs")) {
        return new Response(JSON.stringify({ workflow_runs: [{ id: 999, status: "in_progress" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(null, { status: 204 });
    }) as unknown as typeof fetch;
    const tick3 = await runProducerDirectorTick(env, { nowDate: now, fetchImpl: activeRunFetch });
    expect(tick3.action).toBe("skipped_already_running");

    // 4. Clean idle GitHub Actions -> dispatches & sends Telegram summary!
    const tgAlerts: string[] = [];
    const cleanFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/actions/workflows/autopilot_session.yml/runs")) {
        return new Response(JSON.stringify({ workflow_runs: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(null, { status: 204 });
    }) as unknown as typeof fetch;
    const tick4 = await runProducerDirectorTick(env, {
      nowDate: now,
      fetchImpl: cleanFetch,
      notifyTelegram: async (msg) => {
        tgAlerts.push(msg);
      },
    });
    expect(tick4.action).toBe("dispatched");
    expect(tick4.brief_id).toMatch(/^dir-/);
    expect(tgAlerts).toHaveLength(1);

    // 5. Immediately next 5-minute tick -> cadence gate skips!
    const tick5 = await runProducerDirectorTick(env, {
      nowDate: new Date("2026-12-29T18:05:00Z"),
      fetchImpl: cleanFetch,
    });
    expect(tick5.action).toBe("skipped_cadence");

    // 6. After cadence elapses, if daily budget already used -> budget gate skips!
    await saveDirectorConfig(
      db.asD1(),
      {
        cadence_hours: 4,
        today_utc: "2026-12-29",
        today_spent_usd: 1.5,
        daily_budget_cap_usd: 2.0,
        session_budget_cap_usd: 1.0,
      },
      new Date("2026-12-29T23:55:00Z")
    );
    const tick6 = await runProducerDirectorTick(env, {
      nowDate: new Date("2026-12-29T23:55:00Z"),
      fetchImpl: cleanFetch,
    });
    expect(tick6.action).toBe("skipped_daily_budget");
  });

  it("handles Telegram /director on, /director brief, and /director off commands", async () => {
    const db = new MockRadarD1();
    const env = createDirectorTestEnv(db);
    const sentMessages: string[] = [];
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("api.telegram.org")) {
        const body = JSON.parse(String(init?.body || "{}")) as { text?: string };
        sentMessages.push(body.text || "");
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response(null, { status: 204 });
    }) as unknown as typeof fetch;

    const rOn = await processTelegramUpdate(
      env,
      { update_id: 101, message: { chat: { id: 777001 }, text: "/director on" } },
      { fetchImpl: mockFetch }
    );
    expect(rOn).toBe("cmd_director_on");
    expect(sentMessages[0]).toContain("ENABLED");

    const rBrief = await processTelegramUpdate(
      env,
      { update_id: 102, message: { chat: { id: 777001 }, text: "/director brief sammy virji" } },
      { fetchImpl: mockFetch }
    );
    expect(rBrief).toBe("cmd_director_brief");
    expect(sentMessages[1]).toContain("Director Brief");

    const rOff = await processTelegramUpdate(
      env,
      { update_id: 103, message: { chat: { id: 777001 }, text: "/director off" } },
      { fetchImpl: mockFetch }
    );
    expect(rOff).toBe("cmd_director_off");
    expect(sentMessages[2]).toContain("PAUSED");
  });
});
