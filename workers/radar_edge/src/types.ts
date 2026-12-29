import { z } from "zod";

export const RADAR_CATEGORIES = [
  "Full-Song Gen",
  "Stem Sep",
  "Live / Layer",
  "Inpaint / Edit",
  "Mix / Master",
  "MIR / Critic",
  "Symbolic / MIDI",
] as const;

export type RadarCategory = (typeof RADAR_CATEGORIES)[number];

export const RadarCategorySchema = z.enum(RADAR_CATEGORIES);

export const TriageTierSchema = z.enum([
  "P0_BREAKTHROUGH",
  "P1_NOTABLE",
  "P2_WATCHLIST",
  "NOISE",
]);
export type TriageTier = z.infer<typeof TriageTierSchema>;

export const DiffSeveritySchema = z.enum([
  "S0_SIGNAL",
  "S1_NOTABLE",
  "S2_ALERT",
  "S3_UPGRADE_TRIGGER",
]);
export type DiffSeverity = z.infer<typeof DiffSeveritySchema>;

export const DossierVerdictSchema = z.object({
  entity_id: z.string().min(1),
  model_name: z.string().min(1),
  org_or_author: z.string().default(""),
  category: RadarCategorySchema,
  source_url: z.string().url(),
  repo_url: z.string().default(""),
  license: z.string().min(1),
  is_noncommercial: z.boolean(),
  dataset_license_notice: z.string().default(""),
  quality_score: z.number().min(0).max(100),
  l4_fit_score: z.number().min(0).max(100),
  license_score: z.number().min(0).max(100),
  velocity_score: z.number().min(0).max(100),
  vram_gb: z.number().min(0).max(512).default(0),
  sample_rate_hz: z.number().int().min(8000).max(192000).default(48000),
  audio_swarm_fit_summary: z.string().min(1),
  benchmark_evidence: z.array(z.string()).default([]),
  integration_risks: z.array(z.string()).default([]),
  recommended_action: z.enum([
    "UPGRADE_NOW",
    "WATCHLIST",
    "PRIVATE_DJ_PREP_ONLY",
    "SKIP",
  ]),
});

export type DossierVerdict = z.infer<typeof DossierVerdictSchema>;

export interface CandidateEntity {
  entity_id: string;
  source_name: "huggingface" | "github" | "hn_algolia" | "modelscope" | "arxiv" | "mvsep" | "manual";
  category_hint: RadarCategory | "";
  title: string;
  org_or_author: string;
  source_url: string;
  repo_url?: string;
  published_or_modified_utc: string;
  summary: string;
  is_silent_weight?: boolean;
  likes_or_stars?: number;
  weight_files?: string[];
  raw_meta?: Record<string, unknown>;
}

export interface TriageDecision {
  entity_id: string;
  tier: TriageTier;
  category: RadarCategory;
  reason: string;
}

export interface LeaderboardRow {
  entity_id: string;
  category: RadarCategory;
  rank_current: number;
  rank_prev: number;
  rank_delta: number;
  model_name: string;
  org_or_author: string;
  source_url: string;
  repo_url: string;
  license: string;
  is_noncommercial: number;
  commercial_allowed: number;
  upgrade_triggered: number;
  is_incumbent: number;
  is_silent_weight: number;
  status_badge: string;
  quality_score: number;
  l4_fit_score: number;
  license_score: number;
  velocity_score: number;
  composite_score: number;
  delta_vs_incumbent: number;
  vram_gb: number;
  sample_rate_hz: number;
  dataset_license_notice: string;
  summary: string;
  updated_utc: string;
}

export interface DiffEventRow {
  event_id: string;
  tick_utc: string;
  severity: DiffSeverity;
  category: string;
  entity_id: string;
  model_name: string;
  source_name: string;
  summary: string;
  delta_json: string;
}

export interface DeepDiveWorkflowPayload {
  entity_id: string;
  source_url: string;
  title: string;
  source_name: string;
  category_hint?: string;
  summary?: string;
  is_silent_weight?: boolean;
  requested_by?: "cron" | "studio" | "telegram" | "webhook";
  reply_chat_id?: string;
}

export interface RateLimitOutcome {
  success: boolean;
}

export interface RateLimitBinding {
  limit(options: { key: string }): Promise<RateLimitOutcome>;
}

export interface WorkflowBinding<P = unknown> {
  create(options: { id?: string; params: P }): Promise<{ id: string }>;
}

export interface RadarEnv {
  RADAR_DB: D1Database;
  DEEP_DIVE_WORKFLOW: WorkflowBinding<DeepDiveWorkflowPayload>;
  RADAR_RATE_LIMITER?: RateLimitBinding;
  ALLOWED_ORIGIN?: string;
  DAILY_BUDGET_CAP_USD?: string;
  GITHUB_REPO?: string;
  RADAR_COOLDOWN_DAYS?: string;
  RADAR_PASSPHRASE_SALT?: string;
  RADAR_PASSPHRASE_HASH?: string;
  RADAR_JWT_SECRET?: string;
  GEMINI_API_KEY?: string;
  RADAR_NEON_DATABASE_URL?: string;
  HF_TOKEN?: string;
  HF_WEBHOOK_SECRET?: string;
  GITHUB_TOKEN?: string;
  GDRIVE_CLIENT_ID?: string;
  GDRIVE_CLIENT_SECRET?: string;
  GDRIVE_REFRESH_TOKEN?: string;
  STUDIO_JWT_TTL_SEC?: string;
  TELEGRAM_BOT_TOKEN?: string;
  TELEGRAM_WEBHOOK_SECRET?: string;
  TELEGRAM_ALLOWED_CHAT_IDS?: string;
}
