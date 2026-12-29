import { afterEach, describe, expect, it, vi } from "vitest";
import { derivePassphraseHashHex, STUDIO_JWT_TTL_SECONDS } from "../src/auth_guard";
import { createRadarApp } from "../src/index";
import { resetStudioDriveTokenCache } from "../src/studio_proxy";
import type { DeepDiveWorkflowPayload, RadarEnv } from "../src/types";
import { MockRadarD1 } from "./mocks/mock_d1";

function createStudioTestEnv(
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
    ALLOWED_ORIGIN: "https://boolyaudio.com,https://www.boolyaudio.com,https://boolybmc.github.io",
    DAILY_BUDGET_CAP_USD: "2.00",
    GITHUB_REPO: "boolybmc/Audio-swarm",
    RADAR_COOLDOWN_DAYS: "7",
    RADAR_PASSPHRASE_SALT: "studio-salt-2026",
    RADAR_JWT_SECRET: "studio-jwt-secret-key-at-least-32-bytes",
    GITHUB_TOKEN: "gh-server-token-placeholder",
    GDRIVE_CLIENT_ID: "test-gdrive-client.apps.googleusercontent.com",
    GDRIVE_CLIENT_SECRET: "test-gdrive-secret",
    GDRIVE_REFRESH_TOKEN: "test-gdrive-refresh-token",
    ...overrides,
  };
}

describe("Booly Audio 1-Login Server-Side Studio Backend (/api/studio/*)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    resetStudioDriveTokenCache();
  });

  it("exposes public /api/studio/status capabilities and supports PUT CORS preflight for boolyaudio.com", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("club-master-pass", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    const preflight = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/upload", {
        method: "OPTIONS",
        headers: {
          Origin: "https://boolyaudio.com",
          "Access-Control-Request-Method": "PUT",
          "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
      }),
      env
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("Access-Control-Allow-Origin")).toBe("https://boolyaudio.com");
    expect(preflight.headers.get("Access-Control-Allow-Methods")).toContain("PUT");

    const statusRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/status", {
        headers: { Origin: "https://boolyaudio.com" },
      }),
      env
    );
    expect(statusRes.status).toBe(200);
    const body = (await statusRes.json()) as Record<string, unknown>;
    expect(body.studio_backend).toBe(true);
    expect(body.auth_configured).toBe(true);
    expect(body.github_configured).toBe(true);
    expect(body.drive_configured).toBe(true);
    expect(body.repo).toBe("boolybmc/Audio-swarm");
  });

  it("issues a 30-day Studio JWT via POST /api/studio/auth and rejects invalid passphrases", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("booly-secret-2026", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    const badRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "wrong" }),
      }),
      env
    );
    expect(badRes.status).toBe(401);

    const okRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "booly-secret-2026" }),
      }),
      env
    );
    expect(okRes.status).toBe(200);
    const payload = (await okRes.json()) as {
      token: string;
      expires_in_sec: number;
      studio: { drive_configured: boolean; github_configured: boolean };
    };
    expect(payload.token).toMatch(/^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/);
    expect(payload.expires_in_sec).toBe(STUDIO_JWT_TTL_SECONDS);
    expect(payload.studio.drive_configured).toBe(true);
    expect(payload.studio.github_configured).toBe(true);
  });

  it("enforces JWT, strict event allowlist, and 1-key client_payload.job on POST /api/studio/dispatch", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("booly-secret-2026", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    // Unauthenticated rejected with 401
    const unauth = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ event_type: "new_track_ingest", client_payload: { job: {} } }),
      }),
      env
    );
    expect(unauth.status).toBe(401);

    const authRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "booly-secret-2026" }),
      }),
      env
    );
    const { token } = (await authRes.json()) as { token: string };

    // Unknown event_type blocked
    const badEvent = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({ event_type: "evil_event", client_payload: { job: {} } }),
      }),
      env
    );
    expect(badEvent.status).toBe(400);

    // Extra keys outside client_payload.job blocked
    const badPayload = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({
          event_type: "new_track_ingest",
          client_payload: { job: {}, extra: true },
        }),
      }),
      env
    );
    expect(badPayload.status).toBe(400);

    // Valid dispatch forwards to GitHub with server GITHUB_TOKEN
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(null, { status: 204 })
    );
    const okDispatch = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({
          event_type: "new_track_ingest",
          client_payload: { job: { target_genre: "uk_garage", original_filename: "" } },
        }),
      }),
      env
    );
    expect(okDispatch.status).toBe(202);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [ghUrl, ghInit] = fetchSpy.mock.calls[0]!;
    expect(String(ghUrl)).toBe("https://api.github.com/repos/boolybmc/Audio-swarm/dispatches");
    expect((ghInit?.headers as Record<string, string>).Authorization).toBe(
      "Bearer gh-server-token-placeholder"
    );
  });

  it("enforces path allowlist on GET /api/studio/file and proxies GET /api/studio/runs", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("booly-secret-2026", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    const authRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "booly-secret-2026" }),
      }),
      env
    );
    const { token } = (await authRes.json()) as { token: string };

    // Path traversal or arbitrary files blocked
    const forbidden = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/file?path=../.env", {
        headers: { Authorization: `Bearer ${token}` },
      }),
      env
    );
    expect(forbidden.status).toBe(400);

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response('{"status":"completed"}', { status: 200 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ workflow_runs: [{ run_number: 42, status: "completed" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );

    const fileRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/file?path=docs/latest_status.json", {
        headers: { Authorization: `Bearer ${token}` },
      }),
      env
    );
    expect(fileRes.status).toBe(200);
    expect(await fileRes.text()).toContain("completed");

    const runsRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/runs", {
        headers: { Authorization: `Bearer ${token}` },
      }),
      env
    );
    expect(runsRes.status).toBe(200);
    const runsBody = (await runsRes.json()) as { workflow_runs: Array<{ run_number: number }> };
    expect(runsBody.workflow_runs[0]?.run_number).toBe(42);
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("refreshes Google Drive OAuth token server-side, lists audio files without .lock, and blocks invalid uploads", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("booly-secret-2026", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    const authRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "booly-secret-2026" }),
      }),
      env
    );
    const { token } = (await authRes.json()) as { token: string };

    // Mock token refresh + root folder + Input/Output/References lookup + file list + resumable upload init & PUT
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "https://oauth2.googleapis.com/token") {
        return new Response(
          JSON.stringify({ access_token: "server-drive-access-token", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("Audio-swarm")) {
        return new Response(JSON.stringify({ files: [{ id: "root-id", name: "Audio-swarm" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("mimeType%20%3D%20%27application%2Fvnd.google-apps.folder%27")) {
        return new Response(
          JSON.stringify({
            files: [{ id: "sub-folder-id", name: "Input" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.startsWith("https://www.googleapis.com/drive/v3/files?")) {
        return new Response(
          JSON.stringify({
            files: [
              { id: "f-1", name: "club_cut.wav", mimeType: "audio/wav", size: "123456" },
              { id: "f-lock", name: "job.lock", mimeType: "text/plain", size: "10" },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("uploadType=resumable")) {
        return new Response(null, {
          status: 200,
          headers: { Location: "https://www.googleapis.com/upload/drive/v3/session/abc123" },
        });
      }
      if (url === "https://www.googleapis.com/upload/drive/v3/session/abc123") {
        return new Response(
          JSON.stringify({ id: "uploaded-wav-id", name: "my_dub.wav", size: "4" }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      throw new Error(`Unexpected fetch URL in test: ${url}`);
    });

    const listRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/files?tab=input", {
        headers: { Authorization: `Bearer ${token}` },
      }),
      env
    );
    expect(listRes.status).toBe(200);
    const listData = (await listRes.json()) as { files: Array<{ name: string }> };
    expect(listData.files.map((f) => f.name)).toEqual(["club_cut.wav"]);

    // .lock file upload must be rejected
    const lockRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/upload?folder=input&name=bad.lock", {
        method: "PUT",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "text/plain" },
        body: "nope",
      }),
      env
    );
    expect(lockRes.status).toBe(400);

    // Valid .wav upload reuses cached access token (no second OAuth token refresh)
    const uploadRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/upload?folder=input&name=my_dub.wav", {
        method: "PUT",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "audio/wav" },
        body: new Uint8Array([0x52, 0x49, 0x46, 0x46]),
      }),
      env
    );
    expect(uploadRes.status).toBe(200);
    const uploaded = (await uploadRes.json()) as { id: string; name: string };
    expect(uploaded.id).toBe("uploaded-wav-id");
    expect(uploaded.name).toBe("my_dub.wav");

    const oauthCalls = fetchSpy.mock.calls.filter(
      ([u]) => String(u) === "https://oauth2.googleapis.com/token"
    );
    expect(oauthCalls.length).toBe(1);
  });

  it("streams private Drive audio with Range scrubbing, enforces JWT, and rejects invalid or .lock files", async () => {
    const db = new MockRadarD1();
    const passHash = await derivePassphraseHashHex("booly-secret-2026", "studio-salt-2026");
    const env = createStudioTestEnv(db, { RADAR_PASSPHRASE_HASH: passHash });
    const app = createRadarApp();

    // Unauthenticated request rejected
    const unauth = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/stream?fileId=validFileId12345"),
      env
    );
    expect(unauth.status).toBe(401);

    const authRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passphrase: "booly-secret-2026" }),
      }),
      env
    );
    const { token } = (await authRes.json()) as { token: string };

    // Bad fileId rejected with 400
    const badId = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/stream?fileId=../etc", {
        headers: { Authorization: `Bearer ${token}` },
      }),
      env
    );
    expect(badId.status).toBe(400);

    let capturedMediaRange = "";
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "https://oauth2.googleapis.com/token") {
        return new Response(
          JSON.stringify({ access_token: "server-drive-access-token", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("/files/lockFileId12345?")) {
        return new Response(
          JSON.stringify({
            id: "lockFileId12345",
            name: "session.lock",
            mimeType: "text/plain",
            size: "12",
            trashed: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("/files/mp3MasterId12345?fields=")) {
        return new Response(
          JSON.stringify({
            id: "mp3MasterId12345",
            name: "ukg_club_master.mp3",
            mimeType: "audio/mpeg",
            size: "2048",
            trashed: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("/files/mp3MasterId12345?alt=media")) {
        const hdrs = (init?.headers || {}) as Record<string, string>;
        capturedMediaRange = hdrs.Range || "";
        return new Response(new Uint8Array([0x49, 0x44, 0x33, 0x04]), {
          status: 206,
          headers: {
            "Content-Type": "audio/mpeg",
            "Content-Length": "4",
            "Content-Range": "bytes 0-3/2048",
          },
        });
      }
      throw new Error(`Unexpected fetch URL in stream test: ${url}`);
    });

    // .lock file must be blocked
    const lockRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/stream?fileId=lockFileId12345", {
        headers: { Authorization: `Bearer ${token}`, Origin: "https://boolyaudio.com" },
      }),
      env
    );
    expect(lockRes.status).toBe(400);

    // Valid audio stream forwards Range and preserves 206 + CORS headers
    const streamRes = await app.fetch(
      new Request("https://radar.boolyaudio.com/api/studio/drive/stream?fileId=mp3MasterId12345", {
        headers: {
          Authorization: `Bearer ${token}`,
          Origin: "https://boolyaudio.com",
          Range: "bytes=0-3",
        },
      }),
      env
    );
    expect(streamRes.status).toBe(206);
    expect(capturedMediaRange).toBe("bytes=0-3");
    expect(streamRes.headers.get("Content-Type")).toBe("audio/mpeg");
    expect(streamRes.headers.get("Content-Range")).toBe("bytes 0-3/2048");
    expect(streamRes.headers.get("Accept-Ranges")).toBe("bytes");
    expect(streamRes.headers.get("Access-Control-Allow-Origin")).toBe("https://boolyaudio.com");
    expect(streamRes.headers.get("Access-Control-Expose-Headers")).toContain("Content-Range");
    const bytes = new Uint8Array(await streamRes.arrayBuffer());
    expect(Array.from(bytes)).toEqual([0x49, 0x44, 0x33, 0x04]);
  });
});

