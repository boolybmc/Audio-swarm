import type { DiffSeverity, DossierVerdict, LeaderboardRow, RadarCategory } from "./types";

export const UPGRADE_MIN_DELTA = 3.0;
export const UPGRADE_MIN_LICENSE_SCORE = 72.0;
export const UPGRADE_MIN_L4_FIT_SCORE = 80.0;

// Gemini 4 Neon Flex pricing per 1,000,000 tokens
export const FLEX_FRESH_INPUT_USD_PER_M = 1.5;
export const FLEX_CACHED_INPUT_USD_PER_M = 0.075;
export const FLEX_OUTPUT_AND_THINKING_USD_PER_M = 7.5;

export interface CompositeInputs {
  quality_score: number;
  l4_fit_score: number;
  license_score: number;
  velocity_score: number;
}

/**
 * Composite = 0.40 * Q + 0.25 * L4 + 0.20 * Lic + 0.15 * Vel
 */
export function computeCompositeScore(inputs: CompositeInputs): number {
  const raw =
    0.4 * inputs.quality_score +
    0.25 * inputs.l4_fit_score +
    0.2 * inputs.license_score +
    0.15 * inputs.velocity_score;
  const clamped = Math.max(0, Math.min(100, raw));
  return Number(clamped.toFixed(2));
}

export function isNonCommercialLicense(license: string, explicitNonCommercial = false): boolean {
  if (explicitNonCommercial) return true;
  const lower = license.trim().toLowerCase();
  return [
    "cc-by-nc",
    "cc by-nc",
    "non-commercial",
    "noncommercial",
    "nc-4.0",
    "nc-sa",
    "nc-nd",
    "research-only",
  ].some((marker) => lower.includes(marker));
}

export interface UpgradeEvaluation {
  commercialAllowed: boolean;
  upgradeTriggered: boolean;
  statusBadge: string;
  severity: DiffSeverity;
  deltaVsIncumbent: number;
  reason: string;
}

/**
 * Enforces the Commercial Upgrade Trigger policy:
 * - delta >= 3.0
 * - license_score >= 72
 * - l4_fit_score >= 80
 * - CC-BY-NC / non-commercial models can NEVER trigger `S3_UPGRADE_TRIGGER`
 *   and are stamped `PRIVATE_DJ_PREP_ONLY`.
 */
export function evaluateCommercialUpgrade(params: {
  compositeScore: number;
  incumbentComposite: number;
  license: string;
  isNonCommercial?: boolean;
  licenseScore: number;
  l4FitScore: number;
  isIncumbent?: boolean;
}): UpgradeEvaluation {
  const delta = Number((params.compositeScore - params.incumbentComposite).toFixed(2));
  const nonCommercial = isNonCommercialLicense(params.license, Boolean(params.isNonCommercial));

  if (nonCommercial) {
    return {
      commercialAllowed: false,
      upgradeTriggered: false,
      statusBadge: "PRIVATE_DJ_PREP_ONLY",
      severity: delta >= UPGRADE_MIN_DELTA ? "S2_ALERT" : "S1_NOTABLE",
      deltaVsIncumbent: delta,
      reason: `Non-commercial license (${params.license}) blocked from commercial S3_UPGRADE_TRIGGER.`,
    };
  }

  if (params.isIncumbent) {
    return {
      commercialAllowed: true,
      upgradeTriggered: false,
      statusBadge: "INCUMBENT",
      severity: "S1_NOTABLE",
      deltaVsIncumbent: 0,
      reason: "Active category incumbent.",
    };
  }

  if (
    delta >= UPGRADE_MIN_DELTA &&
    params.licenseScore >= UPGRADE_MIN_LICENSE_SCORE &&
    params.l4FitScore >= UPGRADE_MIN_L4_FIT_SCORE
  ) {
    return {
      commercialAllowed: true,
      upgradeTriggered: true,
      statusBadge: "UPGRADE_TRIGGER",
      severity: "S3_UPGRADE_TRIGGER",
      deltaVsIncumbent: delta,
      reason: `Commercial upgrade triggered: +${delta.toFixed(2)} >= ${UPGRADE_MIN_DELTA}, lic=${params.licenseScore} >= ${UPGRADE_MIN_LICENSE_SCORE}, L4=${params.l4FitScore} >= ${UPGRADE_MIN_L4_FIT_SCORE}.`,
    };
  }

  return {
    commercialAllowed: true,
    upgradeTriggered: false,
    statusBadge: "TRACKED",
    severity: delta >= 1.0 ? "S2_ALERT" : "S1_NOTABLE",
    deltaVsIncumbent: delta,
    reason: `Below commercial upgrade gate (delta=${delta.toFixed(2)}, lic=${params.licenseScore}, L4=${params.l4FitScore}).`,
  };
}

export interface GeminiUsageTokens {
  freshInputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  thinkingTokens?: number;
}

/**
 * Exact Gemini 4 Neon Flex cost math:
 * - $1.50 / 1M fresh input tokens
 * - $0.075 / 1M cached input tokens (95% implicit cache discount)
 * - $7.50 / 1M output + thinking tokens
 */
export function computeGeminiNeonFlexCostUsd(usage: GeminiUsageTokens): number {
  const freshIn = Math.max(0, usage.freshInputTokens);
  const cachedIn = Math.max(0, usage.cachedInputTokens);
  const outAndThink = Math.max(0, usage.outputTokens) + Math.max(0, usage.thinkingTokens ?? 0);

  const usd =
    (freshIn / 1_000_000) * FLEX_FRESH_INPUT_USD_PER_M +
    (cachedIn / 1_000_000) * FLEX_CACHED_INPUT_USD_PER_M +
    (outAndThink / 1_000_000) * FLEX_OUTPUT_AND_THINKING_USD_PER_M;

  return Number(usd.toFixed(6));
}

export interface RecomputeResult {
  updatedRow: LeaderboardRow;
  incumbentComposite: number;
  upgradeEvaluation: UpgradeEvaluation;
  categoryRows: LeaderboardRow[];
}

export async function upsertAndRecomputeCategory(
  db: D1Database,
  verdict: DossierVerdict,
  options: { isSilentWeight?: boolean; nowIso?: string } = {}
): Promise<RecomputeResult> {
  const nowIso = options.nowIso || new Date().toISOString();
  const compositeScore = computeCompositeScore({
    quality_score: verdict.quality_score,
    l4_fit_score: verdict.l4_fit_score,
    license_score: verdict.license_score,
    velocity_score: verdict.velocity_score,
  });

  const existingRowsRes = await db
    .prepare(
      "SELECT * FROM leaderboard_live WHERE category = ? ORDER BY rank_current ASC, entity_id ASC"
    )
    .bind(verdict.category)
    .all<LeaderboardRow>();
  const existingRows = existingRowsRes.results ?? [];

  const prevByEntity = new Map<string, LeaderboardRow>();
  let incumbentComposite = 0;
  for (const row of existingRows) {
    prevByEntity.set(row.entity_id, row);
    if (row.is_incumbent === 1) {
      incumbentComposite = Math.max(incumbentComposite, Number(row.composite_score));
    }
  }
  if (incumbentComposite === 0 && existingRows.length > 0) {
    incumbentComposite = Math.max(...existingRows.map((r) => Number(r.composite_score)));
  }

  const prevEntry = prevByEntity.get(verdict.entity_id);
  const isIncumbent = prevEntry?.is_incumbent === 1;
  const nonCommercial = isNonCommercialLicense(verdict.license, verdict.is_noncommercial);

  const evalResult = evaluateCommercialUpgrade({
    compositeScore,
    incumbentComposite,
    license: verdict.license,
    isNonCommercial: nonCommercial,
    licenseScore: verdict.license_score,
    l4FitScore: verdict.l4_fit_score,
    isIncumbent,
  });

  const candidateRow: LeaderboardRow = {
    entity_id: verdict.entity_id,
    category: verdict.category as RadarCategory,
    rank_current: prevEntry?.rank_current ?? existingRows.length + 1,
    rank_prev: prevEntry?.rank_current ?? 0,
    rank_delta: 0,
    model_name: verdict.model_name,
    org_or_author: verdict.org_or_author,
    source_url: verdict.source_url,
    repo_url: verdict.repo_url,
    license: verdict.license,
    is_noncommercial: nonCommercial ? 1 : 0,
    commercial_allowed: evalResult.commercialAllowed ? 1 : 0,
    upgrade_triggered: evalResult.upgradeTriggered ? 1 : 0,
    is_incumbent: isIncumbent ? 1 : 0,
    is_silent_weight: options.isSilentWeight || prevEntry?.is_silent_weight === 1 ? 1 : 0,
    status_badge: evalResult.statusBadge,
    quality_score: verdict.quality_score,
    l4_fit_score: verdict.l4_fit_score,
    license_score: verdict.license_score,
    velocity_score: verdict.velocity_score,
    composite_score: compositeScore,
    delta_vs_incumbent: evalResult.deltaVsIncumbent,
    vram_gb: verdict.vram_gb,
    sample_rate_hz: verdict.sample_rate_hz,
    dataset_license_notice: verdict.dataset_license_notice,
    summary: verdict.audio_swarm_fit_summary,
    updated_utc: nowIso,
  };

  const merged = existingRows.filter((r) => r.entity_id !== verdict.entity_id);
  merged.push(candidateRow);

  merged.sort((a, b) => {
    if (b.composite_score !== a.composite_score) {
      return b.composite_score - a.composite_score;
    }
    return a.entity_id.localeCompare(b.entity_id);
  });

  const reranked: LeaderboardRow[] = merged.map((row, idx) => {
    const newRank = idx + 1;
    const oldRank = prevByEntity.get(row.entity_id)?.rank_current ?? 0;
    const rankDelta = oldRank > 0 ? oldRank - newRank : 0;
    return {
      ...row,
      rank_prev: oldRank,
      rank_current: newRank,
      rank_delta: rankDelta,
    };
  });

  const stmts = reranked.map((row) =>
    db
      .prepare(
        "INSERT OR REPLACE INTO leaderboard_live (" +
          "entity_id, category, rank_current, rank_prev, rank_delta, model_name, org_or_author, " +
          "source_url, repo_url, license, is_noncommercial, commercial_allowed, upgrade_triggered, " +
          "is_incumbent, is_silent_weight, status_badge, quality_score, l4_fit_score, " +
          "license_score, velocity_score, composite_score, delta_vs_incumbent, vram_gb, " +
          "sample_rate_hz, dataset_license_notice, summary, updated_utc" +
          ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
      )
      .bind(
        row.entity_id,
        row.category,
        row.rank_current,
        row.rank_prev,
        row.rank_delta,
        row.model_name,
        row.org_or_author,
        row.source_url,
        row.repo_url,
        row.license,
        row.is_noncommercial,
        row.commercial_allowed,
        row.upgrade_triggered,
        row.is_incumbent,
        row.is_silent_weight,
        row.status_badge,
        row.quality_score,
        row.l4_fit_score,
        row.license_score,
        row.velocity_score,
        row.composite_score,
        row.delta_vs_incumbent,
        row.vram_gb,
        row.sample_rate_hz,
        row.dataset_license_notice,
        row.summary,
        row.updated_utc
      )
  );

  if (stmts.length > 0) {
    await db.batch(stmts);
  }

  const finalRow = reranked.find((r) => r.entity_id === verdict.entity_id) ?? candidateRow;
  return {
    updatedRow: finalRow,
    incumbentComposite,
    upgradeEvaluation: evalResult,
    categoryRows: reranked,
  };
}
