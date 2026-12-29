import type { MiddlewareHandler } from "hono";
import type { RadarEnv } from "./types";

export const DEFAULT_ALLOWED_ORIGIN = "https://boolybmc.github.io";
export const DEFAULT_DAILY_BUDGET_CAP_USD = 2.0;
export const JWT_TTL_SECONDS = 7 * 24 * 60 * 60; // 7 days
export const STUDIO_JWT_TTL_SECONDS = 30 * 24 * 60 * 60; // 30 days persistent Studio login
export const PBKDF2_ITERATIONS = 100_000; // Cloudflare Workers Web Crypto max supported iterations

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export function hexToBytes(hex: string): Uint8Array | null {
  const clean = hex.trim().toLowerCase();
  if (clean.length === 0 || clean.length % 2 !== 0 || !/^[0-9a-f]+$/.test(clean)) {
    return null;
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function constantTimeEqualBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  const subtleWithTiming = crypto.subtle as SubtleCrypto & {
    timingSafeEqual?: (x: BufferSource, y: BufferSource) => boolean;
  };
  if (typeof subtleWithTiming.timingSafeEqual === "function") {
    const copyA = new Uint8Array(a.byteLength);
    copyA.set(a);
    const copyB = new Uint8Array(b.byteLength);
    copyB.set(b);
    return subtleWithTiming.timingSafeEqual(copyA, copyB);
  }
  let diff = 0;
  for (let i = 0; i < a.byteLength; i += 1) {
    diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
  }
  return diff === 0;
}

export async function timingSafeEqualStrings(a: string, b: string): Promise<boolean> {
  const [hashA, hashB] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(a)),
    crypto.subtle.digest("SHA-256", encoder.encode(b)),
  ]);
  return constantTimeEqualBytes(new Uint8Array(hashA), new Uint8Array(hashB));
}

export async function sha256Hex(input: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(input));
  return bytesToHex(new Uint8Array(digest));
}

export async function derivePassphraseHashHex(
  passphrase: string,
  salt: string,
  iterations: number = PBKDF2_ITERATIONS
): Promise<string> {
  const keyMaterial = await crypto.subtle.importKey(
    "raw",
    encoder.encode(passphrase),
    "PBKDF2",
    false,
    ["deriveBits"]
  );
  const derivedBits = await crypto.subtle.deriveBits(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt: encoder.encode(salt),
      iterations,
    },
    keyMaterial,
    256
  );
  return bytesToHex(new Uint8Array(derivedBits));
}

export async function verifyPassphrase(
  passphrase: string,
  salt: string,
  expectedHashHex: string,
  iterations: number = PBKDF2_ITERATIONS
): Promise<boolean> {
  if (!passphrase || !salt || !expectedHashHex) {
    return false;
  }
  const expectedBytes = hexToBytes(expectedHashHex);
  if (!expectedBytes || expectedBytes.byteLength !== 32) {
    return false;
  }
  const derivedHex = await derivePassphraseHashHex(passphrase, salt, iterations);
  const derivedBytes = hexToBytes(derivedHex);
  if (!derivedBytes) {
    return false;
  }
  return constantTimeEqualBytes(derivedBytes, expectedBytes);
}

function base64UrlEncodeBytes(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i] ?? 0);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlDecodeToBytes(input: string): Uint8Array | null {
  const padded = input.replace(/-/g, "+").replace(/_/g, "/");
  const mod = padded.length % 4;
  if (mod === 1) return null;
  const normalized = mod === 0 ? padded : padded + "=".repeat(4 - mod);
  try {
    const binary = atob(normalized);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      out[i] = binary.charCodeAt(i);
    }
    return out;
  } catch {
    return null;
  }
}

export interface RadarJwtClaims {
  sub: string;
  iat: number;
  exp: number;
  aud: string;
}

async function importHmacKey(secret: string): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"]
  );
}

export async function signRadarJwt(
  secret: string,
  subject: string = "audio-swarm-studio",
  ttlSeconds: number = JWT_TTL_SECONDS,
  nowEpochSec: number = Math.floor(Date.now() / 1000)
): Promise<string> {
  const header = base64UrlEncodeBytes(
    encoder.encode(JSON.stringify({ alg: "HS256", typ: "JWT" }))
  );
  const claims: RadarJwtClaims = {
    sub: subject,
    iat: nowEpochSec,
    exp: nowEpochSec + ttlSeconds,
    aud: "audio-swarm-radar",
  };
  const payload = base64UrlEncodeBytes(encoder.encode(JSON.stringify(claims)));
  const signingInput = `${header}.${payload}`;
  const key = await importHmacKey(secret);
  const sigBuffer = await crypto.subtle.sign("HMAC", key, encoder.encode(signingInput));
  const sig = base64UrlEncodeBytes(new Uint8Array(sigBuffer));
  return `${signingInput}.${sig}`;
}

export async function verifyRadarJwt(
  secret: string,
  token: string,
  nowEpochSec: number = Math.floor(Date.now() / 1000)
): Promise<RadarJwtClaims | null> {
  if (!secret || !token) return null;
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  const [headerPart, payloadPart, sigPart] = parts;
  if (!headerPart || !payloadPart || !sigPart) return null;

  const headerBytes = base64UrlDecodeToBytes(headerPart);
  const payloadBytes = base64UrlDecodeToBytes(payloadPart);
  const sigBytes = base64UrlDecodeToBytes(sigPart);
  if (!headerBytes || !payloadBytes || !sigBytes) return null;

  let headerJson: { alg?: string; typ?: string };
  let claims: Partial<RadarJwtClaims>;
  try {
    headerJson = JSON.parse(decoder.decode(headerBytes)) as { alg?: string; typ?: string };
    claims = JSON.parse(decoder.decode(payloadBytes)) as Partial<RadarJwtClaims>;
  } catch {
    return null;
  }
  if (headerJson.alg !== "HS256") return null;

  const key = await importHmacKey(secret);
  const expectedSig = new Uint8Array(
    await crypto.subtle.sign("HMAC", key, encoder.encode(`${headerPart}.${payloadPart}`))
  );
  if (!constantTimeEqualBytes(sigBytes, expectedSig)) {
    return null;
  }

  if (
    typeof claims.sub !== "string" ||
    typeof claims.iat !== "number" ||
    typeof claims.exp !== "number" ||
    claims.aud !== "audio-swarm-radar"
  ) {
    return null;
  }
  if (claims.exp <= nowEpochSec) {
    return null;
  }
  return claims as RadarJwtClaims;
}

export function resolveAllowedOrigins(env: RadarEnv): string[] {
  const configured = (env.ALLOWED_ORIGIN || DEFAULT_ALLOWED_ORIGIN)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!configured.includes(DEFAULT_ALLOWED_ORIGIN)) {
    configured.unshift(DEFAULT_ALLOWED_ORIGIN);
  }
  return configured;
}

/**
 * Hono CORS middleware mounted STRICTLY BEFORE any auth middleware.
 * Allows `https://boolybmc.github.io` and handles `OPTIONS` preflight without requiring JWT.
 */
export function createRadarCorsMiddleware(): MiddlewareHandler<{ Bindings: RadarEnv }> {
  return async (c, next) => {
    const allowedOrigins = resolveAllowedOrigins(c.env);
    const reqOrigin = c.req.header("Origin") || "";
    const matchedOrigin = allowedOrigins.includes(reqOrigin)
      ? reqOrigin
      : allowedOrigins[0] || DEFAULT_ALLOWED_ORIGIN;

    c.header("Access-Control-Allow-Origin", matchedOrigin);
    c.header("Vary", "Origin");
    c.header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS");
    c.header(
      "Access-Control-Allow-Headers",
      "Authorization, Content-Type, Range, X-Webhook-Secret, X-Telegram-Bot-Api-Secret-Token"
    );
    c.header(
      "Access-Control-Expose-Headers",
      "Content-Length, Content-Range, Accept-Ranges"
    );
    c.header("Access-Control-Max-Age", "86400");

    if (c.req.method === "OPTIONS") {
      return c.body(null, 204);
    }

    await next();
    return undefined;
  };
}

export async function enforceRateLimit(
  c: { env: RadarEnv; req: { header: (name: string) => string | undefined } },
  bucket: string
): Promise<boolean> {
  const limiter = c.env.RADAR_RATE_LIMITER;
  if (!limiter) return true;
  const clientIp = c.req.header("CF-Connecting-IP") || c.req.header("X-Forwarded-For") || "global";
  const result = await limiter.limit({ key: `${bucket}:${clientIp}` });
  return Boolean(result.success);
}

export function requireRadarJwtMiddleware(): MiddlewareHandler<{
  Bindings: RadarEnv;
  Variables: { radarUser: RadarJwtClaims };
}> {
  return async (c, next) => {
    if (c.req.method === "OPTIONS") {
      return c.body(null, 204);
    }

    const rateOk = await enforceRateLimit(c, "radar_api");
    if (!rateOk) {
      return c.json({ error: "Rate limit exceeded (30 req/60s)" }, 429);
    }

    const authHeader = c.req.header("Authorization") || "";
    const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
    if (!match || !match[1]) {
      return c.json({ error: "Unauthorized: missing Bearer JWT" }, 401);
    }

    const jwtSecret = (c.env.RADAR_JWT_SECRET || "").trim();
    if (!jwtSecret) {
      return c.json({ error: "Server auth misconfigured" }, 503);
    }

    const claims = await verifyRadarJwt(jwtSecret, match[1].trim());
    if (!claims) {
      return c.json({ error: "Unauthorized: invalid or expired JWT" }, 401);
    }

    c.set("radarUser", claims);
    await next();
    return undefined;
  };
}

export interface DailyBudgetReservation {
  allowed: boolean;
  status: "RESERVED" | "DEFERRED_TO_ANTIGRAVITY";
  dayUtc: string;
  estUsd: number;
  spentUsd: number;
  reservedUsd: number;
  hardCapUsd: number;
  remainingUsd: number;
}

export function utcDayKey(date: Date = new Date()): string {
  return date.toISOString().slice(0, 10);
}

export async function getDailySpendSnapshot(
  db: D1Database,
  dayUtc: string = utcDayKey(),
  defaultHardCapUsd: number = DEFAULT_DAILY_BUDGET_CAP_USD
): Promise<{
  day_utc: string;
  spent_usd: number;
  reserved_usd: number;
  hard_cap_usd: number;
  deep_dive_count: number;
  deferred_count: number;
  remaining_usd: number;
}> {
  const row = await db
    .prepare(
      "SELECT day_utc, spent_usd, reserved_usd, hard_cap_usd, deep_dive_count, deferred_count " +
        "FROM daily_spend_ledger WHERE day_utc = ?"
    )
    .bind(dayUtc)
    .first<{
      day_utc: string;
      spent_usd: number;
      reserved_usd: number;
      hard_cap_usd: number;
      deep_dive_count: number;
      deferred_count: number;
    }>();

  if (!row) {
    return {
      day_utc: dayUtc,
      spent_usd: 0,
      reserved_usd: 0,
      hard_cap_usd: defaultHardCapUsd,
      deep_dive_count: 0,
      deferred_count: 0,
      remaining_usd: defaultHardCapUsd,
    };
  }
  const remaining = Math.max(
    0,
    Number((row.hard_cap_usd - row.spent_usd - row.reserved_usd).toFixed(6))
  );
  return { ...row, remaining_usd: remaining };
}

/**
 * Atomically checks and reserves estimated USD against `daily_spend_ledger.hard_cap_usd`
 * ($2.00/day default). Returns `DEFERRED_TO_ANTIGRAVITY` cleanly when the daily cap is hit.
 */
export async function checkAndReserveDailyBudget(
  db: D1Database,
  estUsd: number,
  options?: { dayUtc?: string; hardCapUsd?: number; nowIso?: string }
): Promise<DailyBudgetReservation> {
  const safeEst = Math.max(0, Number(estUsd));
  const nowIso = options?.nowIso || new Date().toISOString();
  const dayUtc = options?.dayUtc || nowIso.slice(0, 10);
  const hardCapUsd = options?.hardCapUsd ?? DEFAULT_DAILY_BUDGET_CAP_USD;

  await db
    .prepare(
      "INSERT OR IGNORE INTO daily_spend_ledger " +
        "(day_utc, spent_usd, reserved_usd, hard_cap_usd, deep_dive_count, deferred_count, updated_utc) " +
        "VALUES (?, 0.0, 0.0, ?, 0, 0, ?)"
    )
    .bind(dayUtc, hardCapUsd, nowIso)
    .run();

  const updateRes = await db
    .prepare(
      "UPDATE daily_spend_ledger " +
        "SET reserved_usd = ROUND(reserved_usd + ?, 6), updated_utc = ? " +
        "WHERE day_utc = ? AND ROUND(spent_usd + reserved_usd + ?, 6) <= hard_cap_usd"
    )
    .bind(safeEst, nowIso, dayUtc, safeEst)
    .run();

  const changes = Number(updateRes.meta?.changes ?? 0);
  if (changes === 1) {
    const snap = await getDailySpendSnapshot(db, dayUtc, hardCapUsd);
    return {
      allowed: true,
      status: "RESERVED",
      dayUtc,
      estUsd: safeEst,
      spentUsd: snap.spent_usd,
      reservedUsd: snap.reserved_usd,
      hardCapUsd: snap.hard_cap_usd,
      remainingUsd: snap.remaining_usd,
    };
  }

  await db
    .prepare(
      "UPDATE daily_spend_ledger SET deferred_count = deferred_count + 1, updated_utc = ? " +
        "WHERE day_utc = ?"
    )
    .bind(nowIso, dayUtc)
    .run();

  const snap = await getDailySpendSnapshot(db, dayUtc, hardCapUsd);
  return {
    allowed: false,
    status: "DEFERRED_TO_ANTIGRAVITY",
    dayUtc,
    estUsd: safeEst,
    spentUsd: snap.spent_usd,
    reservedUsd: snap.reserved_usd,
    hardCapUsd: snap.hard_cap_usd,
    remainingUsd: snap.remaining_usd,
  };
}

export async function settleDailyBudget(
  db: D1Database,
  options: {
    dayUtc: string;
    reservedUsd: number;
    actualUsd: number;
    incrementDeepDive?: boolean;
    nowIso?: string;
  }
): Promise<void> {
  const nowIso = options.nowIso || new Date().toISOString();
  const safeReserved = Math.max(0, Number(options.reservedUsd));
  const safeActual = Math.max(0, Number(options.actualUsd));
  const diveInc = options.incrementDeepDive === false ? 0 : 1;

  await db
    .prepare(
      "UPDATE daily_spend_ledger " +
        "SET reserved_usd = MAX(0.0, ROUND(reserved_usd - ?, 6)), " +
        "    spent_usd = ROUND(spent_usd + ?, 6), " +
        "    deep_dive_count = deep_dive_count + ?, " +
        "    updated_utc = ? " +
        "WHERE day_utc = ?"
    )
    .bind(safeReserved, safeActual, diveInc, nowIso, options.dayUtc)
    .run();
}
