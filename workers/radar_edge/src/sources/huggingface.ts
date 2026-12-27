import { timingSafeEqualStrings } from "../auth_guard";
import type { CandidateEntity } from "../types";
import {
  RADAR_USER_AGENT,
  inferCategoryHint,
  safeSourceFetch,
  type SourceCursorState,
  type SourcePollResult,
} from "./guard";

const HF_WEIGHT_EXTENSION_RE = /\.(safetensors|ckpt|gguf)$/i;
const HF_AUDIO_FILTERS = ["text-to-audio", "audio-to-audio"] as const;
const HF_SPEECH_NOISE_RE =
  /(^|[^a-z0-9])(piper|speecht5|whisper|kokoro|vits|xtts|f5-?tts|cosyvoice|parakeet|orpheus|chatterbox|mms-?tts|text-to-speech|automatic-speech-recognition|voice-activity-detection|speaker-diarization|tts|asr|stt)([^a-z0-9]|$)/i;
const HF_MUSIC_KEEP_RE =
  /(music|song|stem|roformer|demucs|mastering|mixing|midi|inpaint|accompaniment|source-separation|audio-sep|clap2|audiobox|ace-?step|acemusic|sheetsage|yue2|magenta|lavasr|stemfx|deformer|muscriptor|bpm|drum|synth|dj)/i;

export function isSpeechOnlyNoiseModel(
  repoId: string,
  tags: string[] = [],
  pipelineTag = ""
): boolean {
  const haystack = `${repoId} ${pipelineTag} ${tags.join(" ")}`;
  if (HF_MUSIC_KEEP_RE.test(haystack)) {
    return false;
  }
  return HF_SPEECH_NOISE_RE.test(haystack);
}

export interface HuggingFaceModelApiItem {
  id?: string;
  modelId?: string;
  author?: string;
  lastModified?: string;
  likes?: number;
  downloads?: number;
  tags?: string[];
  siblings?: Array<{ rfilename?: string }>;
  cardData?: { license?: string; pipeline_tag?: string };
}

export function isSilentWeightCandidate(item: HuggingFaceModelApiItem): {
  isSilentWeight: boolean;
  weightFiles: string[];
} {
  const likes = Number(item.likes ?? 0);
  const weightFiles = (item.siblings ?? [])
    .map((s) => String(s.rfilename ?? ""))
    .filter((name) => HF_WEIGHT_EXTENSION_RE.test(name));

  return {
    isSilentWeight: likes < 50 && weightFiles.length > 0,
    weightFiles,
  };
}

/**
 * Polls Hugging Face `/api/models` with `HF_TOKEN`, `sort=lastModified`, `expand[]`, and `filter=`.
 * - Drops spoofed future timestamps (`lastModified > now()`).
 * - Treats HTTP `401` as gated/missing without retrying.
 * - Drops speech-only TTS/ASR/Whisper/Piper checkpoints that lack music/audio-production keywords.
 * - Flags `HF_SILENT_WEIGHT` when `likes < 50` and `.safetensors`/`.ckpt`/`.gguf` files are present.
 */
export async function pollHuggingFace(options: {
  hfToken?: string;
  cursor?: SourceCursorState | null;
  now?: Date;
  fetchImpl?: typeof fetch;
}): Promise<SourcePollResult> {
  const now = options.now ?? new Date();
  const nowMs = now.getTime();
  const fetchImpl = options.fetchImpl ?? fetch;
  const cursorMs = options.cursor?.cursor_value
    ? Date.parse(options.cursor.cursor_value)
    : Number.NaN;

  const headers: Record<string, string> = {
    Accept: "application/json",
    "User-Agent": RADAR_USER_AGENT,
  };
  if (options.hfToken && options.hfToken.trim()) {
    headers.Authorization = `Bearer ${options.hfToken.trim()}`;
  }

  const seenIds = new Set<string>();
  const candidates: CandidateEntity[] = [];
  let maxValidIso = options.cursor?.cursor_value || "";
  let gatedSkips = 0;

  for (const filterTag of HF_AUDIO_FILTERS) {
    const url = new URL("https://huggingface.co/api/models");
    url.searchParams.set("sort", "lastModified");
    url.searchParams.set("direction", "-1");
    url.searchParams.set("limit", "25");
    url.searchParams.set("filter", filterTag);
    for (const field of ["siblings", "likes", "lastModified", "tags", "cardData", "author"]) {
      url.searchParams.append("expand[]", field);
    }

    const res = await safeSourceFetch(fetchImpl, url.toString(), {
      method: "GET",
      headers,
    });

    // Treat 401 as gated/missing without retry
    if (res.status === 401) {
      gatedSkips += 1;
      continue;
    }
    if (!res.ok) {
      throw new Error(`HuggingFace API HTTP ${res.status} for filter=${filterTag}`);
    }

    const items = (await res.json()) as HuggingFaceModelApiItem[];
    if (!Array.isArray(items)) continue;

    for (const item of items) {
      const repoId = String(item.id || item.modelId || "").trim();
      if (!repoId || seenIds.has(repoId)) continue;

      const rawMod = String(item.lastModified || "").trim();
      const modMs = Date.parse(rawMod);
      if (Number.isNaN(modMs)) continue;

      // Drop spoofed future timestamps (`lastModified > now()`)
      if (modMs > nowMs) {
        continue;
      }

      if (!Number.isNaN(cursorMs) && modMs <= cursorMs) {
        continue;
      }

      seenIds.add(repoId);
      if (!maxValidIso || modMs > Date.parse(maxValidIso)) {
        maxValidIso = new Date(modMs).toISOString();
      }

      const tags = Array.isArray(item.tags) ? item.tags : [];
      if (isSpeechOnlyNoiseModel(repoId, tags, String(item.cardData?.pipeline_tag ?? ""))) {
        continue;
      }

      const { isSilentWeight, weightFiles } = isSilentWeightCandidate(item);
      const author = String(item.author || repoId.split("/")[0] || "");
      const license = item.cardData?.license ? `license:${item.cardData.license}` : "";
      const summaryParts = [
        isSilentWeight ? "[HF_SILENT_WEIGHT]" : "",
        `filter=${filterTag}`,
        `likes=${Number(item.likes ?? 0)}`,
        weightFiles.length > 0 ? `weights=${weightFiles.slice(0, 3).join(",")}` : "",
        license,
        tags.slice(0, 6).join(","),
      ].filter(Boolean);

      candidates.push({
        entity_id: `hf:${repoId}`,
        source_name: "huggingface",
        category_hint: inferCategoryHint(`${repoId} ${tags.join(" ")}`),
        title: repoId,
        org_or_author: author,
        source_url: `https://huggingface.co/${repoId}`,
        repo_url: `https://huggingface.co/${repoId}`,
        published_or_modified_utc: new Date(modMs).toISOString(),
        summary: summaryParts.join(" | "),
        is_silent_weight: isSilentWeight,
        likes_or_stars: Number(item.likes ?? 0),
        weight_files: weightFiles,
        raw_meta: {
          filter: filterTag,
          license: item.cardData?.license ?? null,
          tags,
        },
      });
    }
  }

  return {
    source_name: "huggingface",
    candidates,
    changed: candidates.length > 0,
    skipped_reason:
      gatedSkips === HF_AUDIO_FILTERS.length ? "hf_401_gated_no_retry" : undefined,
    next_cursor: {
      cursor_value: maxValidIso || options.cursor?.cursor_value || now.toISOString(),
      last_polled_utc: now.toISOString(),
      last_success_utc: now.toISOString(),
    },
  };
}

export async function verifyHuggingFaceWebhookSecret(
  headerSecret: string | null | undefined,
  expectedSecret: string | null | undefined
): Promise<boolean> {
  if (!headerSecret || !expectedSecret) return false;
  return timingSafeEqualStrings(headerSecret, expectedSecret);
}

export interface HuggingFaceWebhookPayload {
  event?: { action?: string; scope?: string };
  repo?: {
    name?: string;
    type?: string;
    owner?: { name?: string };
    url?: { web?: string };
  };
  updatedFiles?: Array<{ path?: string }>;
}

export function parseHuggingFaceWebhookCandidate(
  payload: HuggingFaceWebhookPayload,
  now: Date = new Date()
): CandidateEntity | null {
  const repoName = String(payload.repo?.name || "").trim();
  if (!repoName) return null;
  const webUrl = String(payload.repo?.url?.web || `https://huggingface.co/${repoName}`).trim();
  const updatedFiles = (payload.updatedFiles ?? [])
    .map((f) => String(f.path || ""))
    .filter((p) => HF_WEIGHT_EXTENSION_RE.test(p));

  return {
    entity_id: `hf:${repoName}`,
    source_name: "huggingface",
    category_hint: inferCategoryHint(repoName),
    title: repoName,
    org_or_author: String(payload.repo?.owner?.name || repoName.split("/")[0] || ""),
    source_url: webUrl,
    repo_url: webUrl,
    published_or_modified_utc: now.toISOString(),
    summary: `[HF_WEBHOOK:${payload.event?.action || "update"}] weights=${updatedFiles.join(",") || "meta"}`,
    is_silent_weight: updatedFiles.length > 0,
    weight_files: updatedFiles,
  };
}
