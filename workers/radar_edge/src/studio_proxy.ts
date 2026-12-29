import type { Context } from "hono";
import { z } from "zod";
import type { RadarEnv } from "./types";

const DEFAULT_GITHUB_REPO = "boolybmc/Audio-swarm";
const DRIVE_API_BASE = "https://www.googleapis.com/drive/v3";
const DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3";
const GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token";
const AUDIO_EXT_RE = /\.(wav|mp3|aiff|aif|flac|m4a)$/i;
const MAX_UPLOAD_BYTES = 95 * 1024 * 1024; // Safe under Cloudflare Workers 100 MB request cap

const ALLOWED_EVENT_TYPES = [
  "new_track_ingest",
  "audio-swarm-autopilot",
  "audio-swarm-taste-feedback",
  "audio-swarm-director",
] as const;

const ALLOWED_REPO_FILE_RE = /^(SUMMARY\.md|BUILD_LOG\.md|docs\/[A-Za-z0-9._-]+\.json)$/;

const StudioDispatchSchema = z.object({
  event_type: z.enum(ALLOWED_EVENT_TYPES),
  client_payload: z
    .object({
      job: z.record(z.unknown()),
    })
    .strict(),
});

interface CachedDriveToken {
  accessToken: string;
  expiresAtMs: number;
  fingerprint: string;
}

let cachedDriveToken: CachedDriveToken | null = null;

export function resetStudioDriveTokenCache(): void {
  cachedDriveToken = null;
}

export interface StudioCapabilities {
  studio_backend: true;
  auth_configured: boolean;
  github_configured: boolean;
  drive_configured: boolean;
  repo: string;
}

export function getStudioCapabilities(env: RadarEnv): StudioCapabilities {
  const authConfigured = Boolean(
    (env.RADAR_PASSPHRASE_SALT || "").trim() &&
      (env.RADAR_PASSPHRASE_HASH || "").trim() &&
      (env.RADAR_JWT_SECRET || "").trim()
  );
  const githubConfigured = Boolean((env.GITHUB_TOKEN || "").trim());
  const driveConfigured = Boolean(
    (env.GDRIVE_CLIENT_ID || "").trim() &&
      (env.GDRIVE_CLIENT_SECRET || "").trim() &&
      (env.GDRIVE_REFRESH_TOKEN || "").trim()
  );
  return {
    studio_backend: true,
    auth_configured: authConfigured,
    github_configured: githubConfigured,
    drive_configured: driveConfigured,
    repo: (env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO,
  };
}

function githubHeaders(token: string, rawMode = false): Record<string, string> {
  return {
    Authorization: `Bearer ${token}`,
    Accept: rawMode ? "application/vnd.github.raw+json" : "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "booly-audio-studio-worker/1.0",
  };
}

export async function handleStudioDispatch(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  const ghToken = (c.env.GITHUB_TOKEN || "").trim();
  if (!ghToken) {
    return c.json(
      {
        error: "Server GitHub dispatch is not configured yet (missing GITHUB_TOKEN secret).",
        code: "GITHUB_NOT_CONFIGURED",
      },
      503
    );
  }

  let rawBody: unknown;
  try {
    rawBody = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON body" }, 400);
  }

  const parsed = StudioDispatchSchema.safeParse(rawBody);
  if (!parsed.success) {
    return c.json(
      { error: "Invalid dispatch payload", details: parsed.error.flatten().fieldErrors },
      400
    );
  }

  const repo = (c.env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO;
  const res = await fetchFn(`https://api.github.com/repos/${repo}/dispatches`, {
    method: "POST",
    headers: {
      ...githubHeaders(ghToken, false),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(parsed.data),
  });

  if (!res.ok) {
    const errText = await res.text();
    return c.json(
      { error: `GitHub dispatch HTTP ${res.status}: ${errText || res.statusText}` },
      res.status >= 400 && res.status < 600 ? (res.status as 400) : 502
    );
  }

  return c.json({ ok: true, event_type: parsed.data.event_type, repo }, 202);
}

export async function handleStudioRuns(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  const ghToken = (c.env.GITHUB_TOKEN || "").trim();
  if (!ghToken) {
    return c.json(
      {
        error: "Server GitHub runs lookup is not configured yet.",
        code: "GITHUB_NOT_CONFIGURED",
      },
      503
    );
  }

  const repo = (c.env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO;
  const res = await fetchFn(
    `https://api.github.com/repos/${repo}/actions/workflows/swarm_dispatch.yml/runs?per_page=10`,
    { headers: githubHeaders(ghToken, false) }
  );
  if (!res.ok) {
    const errText = await res.text();
    return c.json({ error: `GitHub runs HTTP ${res.status}: ${errText || res.statusText}` }, 502);
  }
  const data = (await res.json()) as { workflow_runs?: unknown[] };
  return c.json({ workflow_runs: Array.isArray(data.workflow_runs) ? data.workflow_runs : [] });
}

export async function handleStudioFile(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  const repoPath = (c.req.query("path") || "").trim();
  if (!ALLOWED_REPO_FILE_RE.test(repoPath) || repoPath.includes("..")) {
    return c.json({ error: "Unsupported or forbidden repository file path" }, 400);
  }

  const ghToken = (c.env.GITHUB_TOKEN || "").trim();
  if (!ghToken) {
    return c.json(
      {
        error: "Server GitHub file proxy is not configured yet.",
        code: "GITHUB_NOT_CONFIGURED",
      },
      503
    );
  }

  const repo = (c.env.GITHUB_REPO || DEFAULT_GITHUB_REPO).trim() || DEFAULT_GITHUB_REPO;
  const res = await fetchFn(
    `https://api.github.com/repos/${repo}/contents/${repoPath}?ref=main`,
    { headers: githubHeaders(ghToken, true) }
  );
  if (!res.ok) {
    return c.json({ error: `File ${repoPath} HTTP ${res.status}` }, res.status === 404 ? 404 : 502);
  }
  const text = await res.text();
  return c.newResponse(text, 200, {
    "Content-Type": repoPath.endsWith(".json")
      ? "application/json; charset=utf-8"
      : "text/plain; charset=utf-8",
    "Cache-Control": "no-store",
  });
}

async function getServerDriveAccessToken(
  env: RadarEnv,
  fetchFn: typeof fetch
): Promise<string> {
  const clientId = (env.GDRIVE_CLIENT_ID || "").trim();
  const clientSecret = (env.GDRIVE_CLIENT_SECRET || "").trim();
  const refreshToken = (env.GDRIVE_REFRESH_TOKEN || "").trim();
  if (!clientId || !clientSecret || !refreshToken) {
    throw new Error("DRIVE_NOT_CONFIGURED");
  }

  const fingerprint = `${clientId.slice(0, 12)}:${refreshToken.slice(-8)}`;
  if (
    cachedDriveToken &&
    cachedDriveToken.fingerprint === fingerprint &&
    Date.now() < cachedDriveToken.expiresAtMs
  ) {
    return cachedDriveToken.accessToken;
  }

  const form = new URLSearchParams({
    client_id: clientId,
    client_secret: clientSecret,
    refresh_token: refreshToken,
    grant_type: "refresh_token",
  });

  const res = await fetchFn(GOOGLE_TOKEN_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form.toString(),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Google OAuth refresh HTTP ${res.status}: ${errText || res.statusText}`);
  }
  const data = (await res.json()) as { access_token?: string; expires_in?: number };
  if (!data.access_token) {
    throw new Error("Google OAuth refresh response missing access_token");
  }
  const ttlSec = Math.max(60, Number(data.expires_in || 3600) - 120);
  cachedDriveToken = {
    accessToken: data.access_token,
    expiresAtMs: Date.now() + ttlSec * 1000,
    fingerprint,
  };
  return data.access_token;
}

async function driveJson<T>(
  accessToken: string,
  url: string,
  fetchFn: typeof fetch,
  init: RequestInit = {}
): Promise<T> {
  const res = await fetchFn(url, {
    ...init,
    headers: {
      ...(init.headers || {}),
      Authorization: `Bearer ${accessToken}`,
    },
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Drive API HTTP ${res.status}: ${errText || res.statusText}`);
  }
  return (await res.json()) as T;
}

async function resolveDriveFolder(
  accessToken: string,
  folderName: string,
  parentId: string | null,
  fetchFn: typeof fetch
): Promise<string> {
  const esc = (s: string) => s.replace(/'/g, "\\'");
  const q = parentId
    ? `'${esc(parentId)}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false`
    : `(name = '${esc(folderName)}' or name = 'Audio-Swarm' or name = 'Audio-swarm') and mimeType = 'application/vnd.google-apps.folder' and trashed = false`;
  const params = new URLSearchParams({ q, fields: "files(id,name)", pageSize: "50" });
  const data = await driveJson<{ files?: Array<{ id: string; name: string }> }>(
    accessToken,
    `${DRIVE_API_BASE}/files?${params.toString()}`,
    fetchFn
  );
  const files = data.files ?? [];
  const exact = files.find((f) => f.name.trim() === folderName);
  if (exact) return exact.id;
  const ci = files.find((f) => f.name.trim().toLowerCase() === folderName.toLowerCase());
  return ci ? ci.id : "";
}

async function createDriveFolder(
  accessToken: string,
  folderName: string,
  parentId: string | null,
  fetchFn: typeof fetch
): Promise<string> {
  const body: Record<string, unknown> = {
    name: folderName,
    mimeType: "application/vnd.google-apps.folder",
  };
  if (parentId) body.parents = [parentId];
  const created = await driveJson<{ id: string }>(
    accessToken,
    `${DRIVE_API_BASE}/files?fields=id,name`,
    fetchFn,
    {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=UTF-8" },
      body: JSON.stringify(body),
    }
  );
  return created.id;
}

async function ensureStudioFolders(
  accessToken: string,
  fetchFn: typeof fetch
): Promise<{ root: string; input: string; references: string; output: string }> {
  const root =
    (await resolveDriveFolder(accessToken, "Audio-swarm", null, fetchFn)) ||
    (await createDriveFolder(accessToken, "Audio-swarm", null, fetchFn));
  const [input, references, output] = await Promise.all([
    resolveDriveFolder(accessToken, "Input", root, fetchFn).then(
      (id) => id || createDriveFolder(accessToken, "Input", root, fetchFn)
    ),
    resolveDriveFolder(accessToken, "References", root, fetchFn).then(
      (id) => id || createDriveFolder(accessToken, "References", root, fetchFn)
    ),
    resolveDriveFolder(accessToken, "Output", root, fetchFn).then(
      (id) => id || createDriveFolder(accessToken, "Output", root, fetchFn)
    ),
  ]);
  return { root, input, references, output };
}

export async function handleStudioDriveFiles(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  let accessToken: string;
  try {
    accessToken = await getServerDriveAccessToken(c.env, fetchFn);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg === "DRIVE_NOT_CONFIGURED") {
      return c.json(
        {
          error: "Server Google Drive is not configured yet (missing GDRIVE_* Worker secrets).",
          code: "DRIVE_NOT_CONFIGURED",
        },
        503
      );
    }
    return c.json({ error: msg }, 502);
  }

  try {
    const tab = (c.req.query("tab") || "input").trim().toLowerCase();
    const folders = await ensureStudioFolders(accessToken, fetchFn);
    let q: string;
    if (tab === "input") {
      q = `'${folders.input}' in parents and trashed = false and mimeType != 'application/vnd.google-apps.folder'`;
    } else if (tab === "references") {
      q = `'${folders.references}' in parents and trashed = false and mimeType != 'application/vnd.google-apps.folder'`;
    } else if (tab === "output") {
      q = `'${folders.output}' in parents and trashed = false and mimeType != 'application/vnd.google-apps.folder'`;
    } else {
      q =
        "trashed = false and mimeType != 'application/vnd.google-apps.folder' and " +
        "(mimeType contains 'audio/' or name contains '.wav' or name contains '.mp3' or " +
        "name contains '.aiff' or name contains '.flac' or name contains '.m4a')";
    }

    const params = new URLSearchParams({
      q,
      fields: "files(id,name,mimeType,size,modifiedTime,webViewLink)",
      orderBy: "modifiedTime desc",
      pageSize: "100",
    });
    const data = await driveJson<{
      files?: Array<{
        id: string;
        name: string;
        mimeType?: string;
        size?: string;
        modifiedTime?: string;
        webViewLink?: string;
      }>;
    }>(accessToken, `${DRIVE_API_BASE}/files?${params.toString()}`, fetchFn);

    const files = (data.files ?? []).filter(
      (f) => !String(f.name || "").toLowerCase().endsWith(".lock")
    );
    return c.json({ files, tab });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return c.json({ error: msg }, 502);
  }
}

export async function handleStudioDriveUpload(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  const rawName = (c.req.query("name") || "").trim();
  const safeName = rawName.replace(/[\\/]/g, "_").trim();
  const folderChoice = (c.req.query("folder") || "input").trim().toLowerCase();

  if (!safeName || !AUDIO_EXT_RE.test(safeName) || safeName.toLowerCase().endsWith(".lock")) {
    return c.json(
      { error: "Filename must end in .wav, .mp3, .aiff, .aif, .flac, or .m4a (no .lock files)." },
      400
    );
  }

  const contentLen = Number.parseInt(c.req.header("Content-Length") || "0", 10);
  if (Number.isFinite(contentLen) && contentLen > MAX_UPLOAD_BYTES) {
    return c.json({ error: "File exceeds 95 MB single-upload Worker limit." }, 413);
  }

  let accessToken: string;
  try {
    accessToken = await getServerDriveAccessToken(c.env, fetchFn);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg === "DRIVE_NOT_CONFIGURED") {
      return c.json(
        {
          error: "Server Google Drive is not configured yet (missing GDRIVE_* Worker secrets).",
          code: "DRIVE_NOT_CONFIGURED",
        },
        503
      );
    }
    return c.json({ error: msg }, 502);
  }

  try {
    const folders = await ensureStudioFolders(accessToken, fetchFn);
    const parentId = folderChoice === "references" ? folders.references : folders.input;
    const mime = c.req.header("Content-Type") || "application/octet-stream";

    const initHeaders: Record<string, string> = {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json; charset=UTF-8",
      "X-Upload-Content-Type": mime,
    };
    if (contentLen > 0) {
      initHeaders["X-Upload-Content-Length"] = String(contentLen);
    }

    const initRes = await fetchFn(
      `${DRIVE_UPLOAD_BASE}/files?uploadType=resumable&fields=id,name,mimeType,size,webViewLink`,
      {
        method: "POST",
        headers: initHeaders,
        body: JSON.stringify({ name: safeName, parents: [parentId] }),
      }
    );
    if (!initRes.ok) {
      const errText = await initRes.text();
      return c.json(
        { error: `Drive upload init HTTP ${initRes.status}: ${errText || initRes.statusText}` },
        502
      );
    }
    const uploadUrl = initRes.headers.get("Location");
    if (!uploadUrl) {
      return c.json({ error: "Google Drive did not return a resumable Location URL" }, 502);
    }

    const bodyBytes = await c.req.arrayBuffer();
    if (bodyBytes.byteLength > MAX_UPLOAD_BYTES) {
      return c.json({ error: "File exceeds 95 MB single-upload Worker limit." }, 413);
    }

    const putRes = await fetchFn(uploadUrl, {
      method: "PUT",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": mime,
      },
      body: bodyBytes,
    });
    if (!putRes.ok) {
      const errText = await putRes.text();
      return c.json(
        { error: `Drive upload PUT HTTP ${putRes.status}: ${errText || putRes.statusText}` },
        502
      );
    }
    const uploaded = (await putRes.json()) as Record<string, unknown>;
    return c.json(uploaded, 200);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return c.json({ error: msg }, 502);
  }
}

const DRIVE_FILE_ID_RE = /^[A-Za-z0-9_-]{8,128}$/;

function inferAudioMimeType(filename: string, driveMime?: string): string {
  const cleanDriveMime = String(driveMime || "").trim().toLowerCase();
  if (cleanDriveMime.startsWith("audio/")) {
    return cleanDriveMime;
  }
  const lower = filename.toLowerCase();
  if (lower.endsWith(".mp3")) return "audio/mpeg";
  if (lower.endsWith(".wav")) return "audio/wav";
  if (lower.endsWith(".aiff") || lower.endsWith(".aif")) return "audio/aiff";
  if (lower.endsWith(".flac")) return "audio/flac";
  if (lower.endsWith(".m4a")) return "audio/mp4";
  return "application/octet-stream";
}

export async function handleStudioDriveStream(
  c: Context<{ Bindings: RadarEnv }>,
  deps: { fetchImpl?: typeof fetch } = {}
): Promise<Response> {
  const fetchFn = deps.fetchImpl ?? fetch;
  const fileId = (c.req.query("fileId") || "").trim();
  if (!DRIVE_FILE_ID_RE.test(fileId)) {
    return c.json({ error: "Invalid or missing Google Drive fileId" }, 400);
  }

  let accessToken: string;
  try {
    accessToken = await getServerDriveAccessToken(c.env, fetchFn);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg === "DRIVE_NOT_CONFIGURED") {
      return c.json(
        {
          error: "Server Google Drive is not configured yet (missing GDRIVE_* Worker secrets).",
          code: "DRIVE_NOT_CONFIGURED",
        },
        503
      );
    }
    return c.json({ error: msg }, 502);
  }

  try {
    const encodedId = encodeURIComponent(fileId);
    const metaRes = await fetchFn(
      `${DRIVE_API_BASE}/files/${encodedId}?fields=id,name,mimeType,size,trashed`,
      {
        headers: { Authorization: `Bearer ${accessToken}` },
      }
    );
    if (metaRes.status === 404) {
      return c.json({ error: "Audio file not found in Google Drive" }, 404);
    }
    if (!metaRes.ok) {
      const errText = await metaRes.text();
      return c.json(
        { error: `Drive metadata HTTP ${metaRes.status}: ${errText || metaRes.statusText}` },
        502
      );
    }

    const meta = (await metaRes.json()) as {
      id?: string;
      name?: string;
      mimeType?: string;
      size?: string;
      trashed?: boolean;
    };
    if (meta.trashed) {
      return c.json({ error: "Audio file is in Google Drive Trash" }, 404);
    }

    const filename = String(meta.name || "").trim();
    const driveMime = String(meta.mimeType || "").trim().toLowerCase();
    const isLock = filename.toLowerCase().endsWith(".lock");
    const isAudio = driveMime.startsWith("audio/") || AUDIO_EXT_RE.test(filename);
    if (isLock || !isAudio) {
      return c.json(
        { error: "Only audio files (.mp3, .wav, .aiff, .flac, .m4a) may be streamed." },
        400
      );
    }

    const mediaHeaders: Record<string, string> = {
      Authorization: `Bearer ${accessToken}`,
    };
    const rangeHeader = c.req.header("Range");
    if (rangeHeader) {
      mediaHeaders.Range = rangeHeader;
    }

    const mediaRes = await fetchFn(`${DRIVE_API_BASE}/files/${encodedId}?alt=media`, {
      headers: mediaHeaders,
    });
    if (mediaRes.status === 404) {
      return c.json({ error: "Audio media payload not found in Google Drive" }, 404);
    }
    if (mediaRes.status === 416) {
      return c.json({ error: "Requested byte range not satisfiable" }, 416);
    }
    if (!mediaRes.ok && mediaRes.status !== 206) {
      const errText = await mediaRes.text();
      return c.json(
        { error: `Drive media stream HTTP ${mediaRes.status}: ${errText || mediaRes.statusText}` },
        502
      );
    }

    const safeHeaderName = (filename || `${fileId}.mp3`).replace(/["\\\r\n]/g, "_");
    const outHeaders: Record<string, string> = {
      "Content-Type": inferAudioMimeType(filename, meta.mimeType),
      "Accept-Ranges": "bytes",
      "Cache-Control": "private, max-age=300",
      "Content-Disposition": `inline; filename="${safeHeaderName}"`,
    };
    const upstreamLen =
      mediaRes.headers.get("Content-Length") || (mediaRes.status === 200 ? meta.size : null);
    if (upstreamLen) {
      outHeaders["Content-Length"] = upstreamLen;
    }
    const upstreamRange = mediaRes.headers.get("Content-Range");
    if (upstreamRange) {
      outHeaders["Content-Range"] = upstreamRange;
    }

    return c.newResponse(mediaRes.body, mediaRes.status as 200 | 206, outHeaders);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return c.json({ error: msg }, 502);
  }
}

