import { neon } from "@neondatabase/serverless";
import { WorkflowEntrypoint, type WorkflowEvent, type WorkflowStep } from "cloudflare:workers";
import {
  DEFAULT_DAILY_BUDGET_CAP_USD,
  checkAndReserveDailyBudget,
  settleDailyBudget,
  utcDayKey,
} from "./auth_guard";
import {
  GEMINI_API_REVISION,
  GEMINI_INTERACTIONS_API_URL,
  buildDeepDiveInteractionRequest,
  extractUsageTokens,
  parseDossierVerdictFromInteraction,
  type GeminiInteractionResponse,
} from "./gemini_rubric";
import { computeGeminiNeonFlexCostUsd, upsertAndRecomputeCategory } from "./leaderboard";
import { sendRadarPushAlert } from "./telegram_bot";
import type { DeepDiveWorkflowPayload, DossierVerdict, RadarEnv } from "./types";

export const ESTIMATED_DEEP_DIVE_RESERVE_USD = 0.09;
export const MAX_POLL_ATTEMPTS = 60;
export const MAX_SUBMIT_FLEX_RETRIES = 4;

export interface DeepDiveWorkflowResult {
  status: "COMPLETED" | "DEFERRED_TO_ANTIGRAVITY" | "FAILED";
  entity_id: string;
  interaction_id?: string;
  verdict?: DossierVerdict;
  severity?: string;
  status_badge?: string;
  actual_cost_usd?: number;
  reason?: string;
}

export async function runDeepDiveWorkflowCore(
  env: RadarEnv,
  payload: DeepDiveWorkflowPayload,
  step: WorkflowStep,
  deps: {
    fetchImpl?: typeof fetch;
    neonClientFactory?: typeof neon;
    nowFn?: () => Date;
  } = {}
): Promise<DeepDiveWorkflowResult> {
  const fetchImpl = deps.fetchImpl ?? fetch;
  const neonFactory = deps.neonClientFactory ?? neon;
  const nowFn = deps.nowFn ?? (() => new Date());

  const hardCapUsd = Number.parseFloat(env.DAILY_BUDGET_CAP_USD || "") || DEFAULT_DAILY_BUDGET_CAP_USD;
  const dayUtc = utcDayKey(nowFn());

  // Step 1: Hard $2.00/day kill switch check & atomic reservation
  const budget = await step.do("check-daily-budget", async () => {
    return checkAndReserveDailyBudget(env.RADAR_DB, ESTIMATED_DEEP_DIVE_RESERVE_USD, {
      dayUtc,
      hardCapUsd,
      nowIso: nowFn().toISOString(),
    });
  });

  if (!budget.allowed) {
    console.log(
      JSON.stringify({
        event: "radar_deep_dive_deferred",
        entity_id: payload.entity_id,
        status: budget.status,
        spent_usd: budget.spentUsd,
        reserved_usd: budget.reservedUsd,
        hard_cap_usd: budget.hardCapUsd,
      })
    );
    return {
      status: "DEFERRED_TO_ANTIGRAVITY",
      entity_id: payload.entity_id,
      reason: `Daily budget cap ($${budget.hardCapUsd.toFixed(2)}/day) reached.`,
    };
  }

  const apiKey = (env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    await settleDailyBudget(env.RADAR_DB, {
      dayUtc,
      reservedUsd: ESTIMATED_DEEP_DIVE_RESERVE_USD,
      actualUsd: 0,
      incrementDeepDive: false,
      nowIso: nowFn().toISOString(),
    });
    return {
      status: "FAILED",
      entity_id: payload.entity_id,
      reason: "GEMINI_API_KEY not configured.",
    };
  }

  // Step 2: Submit Gemini Interactions API v1beta Flex xhigh background job
  // NEVER auto-upgrades service_tier from "flex" to "standard" on 503/429.
  const requestBody = buildDeepDiveInteractionRequest(payload);
  let interactionId = "";

  for (let submitTry = 0; submitTry < MAX_SUBMIT_FLEX_RETRIES; submitTry += 1) {
    const submitRes = await step.do(`submit-gemini-flex-${submitTry}`, async () => {
      const res = await fetchImpl(GEMINI_INTERACTIONS_API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": apiKey,
          "Api-Revision": GEMINI_API_REVISION,
        },
        body: JSON.stringify(requestBody),
      });
      if (res.status === 503 || res.status === 429) {
        return { retryable: true as const, status: res.status, id: "" };
      }
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Gemini submit HTTP ${res.status}: ${errText.slice(0, 240)}`);
      }
      const data = (await res.json()) as GeminiInteractionResponse;
      return { retryable: false as const, status: res.status, id: String(data.id || "") };
    });

    if (!submitRes.retryable && submitRes.id) {
      interactionId = submitRes.id;
      break;
    }
    if (submitRes.retryable && submitTry < MAX_SUBMIT_FLEX_RETRIES - 1) {
      await step.sleep(`flex-submit-backoff-${submitTry}`, "20 seconds");
    }
  }

  if (!interactionId) {
    await settleDailyBudget(env.RADAR_DB, {
      dayUtc,
      reservedUsd: ESTIMATED_DEEP_DIVE_RESERVE_USD,
      actualUsd: 0,
      incrementDeepDive: false,
      nowIso: nowFn().toISOString(),
    });
    return {
      status: "DEFERRED_TO_ANTIGRAVITY",
      entity_id: payload.entity_id,
      reason: "Gemini Flex tier congested (503/429); refused Standard auto-upgrade.",
    };
  }

  // Step 3: Poll GET /v1beta/interactions/{id} up to 60x via step.sleep("wait-xhigh", "20 seconds")
  let completedInteraction: GeminiInteractionResponse | null = null;
  for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt += 1) {
    const pollRes = await step.do(`poll-xhigh-${attempt}`, async () => {
      const res = await fetchImpl(`${GEMINI_INTERACTIONS_API_URL}/${encodeURIComponent(interactionId)}`, {
        method: "GET",
        headers: {
          "x-goog-api-key": apiKey,
          "Api-Revision": GEMINI_API_REVISION,
        },
      });
      if (res.status === 503 || res.status === 429) {
        return { transient: true as const, interaction: null };
      }
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Gemini poll HTTP ${res.status}: ${errText.slice(0, 240)}`);
      }
      const data = (await res.json()) as GeminiInteractionResponse;
      return { transient: false as const, interaction: data };
    });

    if (!pollRes.transient && pollRes.interaction) {
      const st = String(pollRes.interaction.status || "").toLowerCase();
      if (st === "completed") {
        completedInteraction = pollRes.interaction;
        break;
      }
      if (st === "failed" || st === "cancelled" || st === "incomplete") {
        await settleDailyBudget(env.RADAR_DB, {
          dayUtc,
          reservedUsd: ESTIMATED_DEEP_DIVE_RESERVE_USD,
          actualUsd: 0,
          incrementDeepDive: false,
          nowIso: nowFn().toISOString(),
        });
        return {
          status: "FAILED",
          entity_id: payload.entity_id,
          interaction_id: interactionId,
          reason: `Gemini interaction ended with status=${st}: ${pollRes.interaction.error?.message || "unknown"}`,
        };
      }
    }

    if (attempt < MAX_POLL_ATTEMPTS - 1) {
      await step.sleep("wait-xhigh", "20 seconds");
    }
  }

  if (!completedInteraction) {
    await settleDailyBudget(env.RADAR_DB, {
      dayUtc,
      reservedUsd: ESTIMATED_DEEP_DIVE_RESERVE_USD,
      actualUsd: 0,
      incrementDeepDive: false,
      nowIso: nowFn().toISOString(),
    });
    return {
      status: "DEFERRED_TO_ANTIGRAVITY",
      entity_id: payload.entity_id,
      interaction_id: interactionId,
      reason: "Timed out after 60 Flex xhigh poll attempts.",
    };
  }

  // Parse strictly from `steps` array (NOT legacy `outputs`)
  const verdict = parseDossierVerdictFromInteraction(completedInteraction);
  const usageTokens = extractUsageTokens(completedInteraction);
  const actualCostUsd = computeGeminiNeonFlexCostUsd(usageTokens);

  // Step 4: Recompute ranks & deltas, enforce Commercial Upgrade Trigger, write Cold Neon + Hot D1, dispatch alerts
  const finalized = await step.do("persist-dossier-and-alert", async () => {
    const nowIso = nowFn().toISOString();
    const recomputed = await upsertAndRecomputeCategory(env.RADAR_DB, verdict, {
      isSilentWeight: Boolean(payload.is_silent_weight),
      nowIso,
    });

    const { updatedRow, upgradeEvaluation } = recomputed;

    // Persist durable dossier to dedicated Cold Neon Postgres via HTTP neon()
    if (env.RADAR_NEON_DATABASE_URL && env.RADAR_NEON_DATABASE_URL.trim()) {
      const sql = neonFactory(env.RADAR_NEON_DATABASE_URL.trim());
      await sql`
        INSERT INTO research_dossiers (
          entity_id, category, model_name, org_or_author, source_url, repo_url, license,
          is_noncommercial, dataset_license_notice, quality_score, l4_fit_score,
          license_score, velocity_score, composite_score, status_badge, commercial_allowed,
          upgrade_triggered, is_silent_weight, vram_gb, sample_rate_hz, summary,
          dossier_json, interaction_id, estimated_cost_usd, updated_utc
        ) VALUES (
          ${updatedRow.entity_id},
          ${updatedRow.category},
          ${updatedRow.model_name},
          ${updatedRow.org_or_author},
          ${updatedRow.source_url},
          ${updatedRow.repo_url},
          ${updatedRow.license},
          ${updatedRow.is_noncommercial === 1},
          ${updatedRow.dataset_license_notice},
          ${updatedRow.quality_score},
          ${updatedRow.l4_fit_score},
          ${updatedRow.license_score},
          ${updatedRow.velocity_score},
          ${updatedRow.composite_score},
          ${updatedRow.status_badge},
          ${updatedRow.commercial_allowed === 1},
          ${updatedRow.upgrade_triggered === 1},
          ${updatedRow.is_silent_weight === 1},
          ${updatedRow.vram_gb},
          ${updatedRow.sample_rate_hz},
          ${updatedRow.summary},
          ${JSON.stringify(verdict)}::jsonb,
          ${interactionId},
          ${actualCostUsd},
          ${nowIso}::timestamptz
        )
        ON CONFLICT (entity_id) DO UPDATE SET
          quality_score = EXCLUDED.quality_score,
          l4_fit_score = EXCLUDED.l4_fit_score,
          license_score = EXCLUDED.license_score,
          velocity_score = EXCLUDED.velocity_score,
          composite_score = EXCLUDED.composite_score,
          status_badge = EXCLUDED.status_badge,
          commercial_allowed = EXCLUDED.commercial_allowed,
          upgrade_triggered = EXCLUDED.upgrade_triggered,
          summary = EXCLUDED.summary,
          dossier_json = EXCLUDED.dossier_json,
          interaction_id = EXCLUDED.interaction_id,
          estimated_cost_usd = EXCLUDED.estimated_cost_usd,
          updated_utc = EXCLUDED.updated_utc
      `;
    }

    // Update D1 diff_events_5m, seen_entities cooldown, and settle daily_spend_ledger
    const eventId = `dive-${updatedRow.entity_id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 40)}-${Date.parse(nowIso)}`;
    await env.RADAR_DB.prepare(
      "INSERT OR REPLACE INTO diff_events_5m " +
        "(event_id, tick_utc, severity, category, entity_id, model_name, source_name, summary, delta_json) " +
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
      .bind(
        eventId,
        nowIso,
        upgradeEvaluation.severity,
        updatedRow.category,
        updatedRow.entity_id,
        updatedRow.model_name,
        payload.source_name,
        `${updatedRow.model_name} (${updatedRow.composite_score.toFixed(2)}, ${upgradeEvaluation.deltaVsIncumbent >= 0 ? "+" : ""}${upgradeEvaluation.deltaVsIncumbent.toFixed(2)} vs incumbent) — ${upgradeEvaluation.statusBadge}`,
        JSON.stringify({
          rank_current: updatedRow.rank_current,
          rank_delta: updatedRow.rank_delta,
          composite_score: updatedRow.composite_score,
          delta_vs_incumbent: upgradeEvaluation.deltaVsIncumbent,
          status_badge: upgradeEvaluation.statusBadge,
          commercial_allowed: upgradeEvaluation.commercialAllowed,
          cost_usd: actualCostUsd,
        })
      )
      .run();

    await env.RADAR_DB.prepare(
      "UPDATE seen_entities SET last_deep_dive_utc = ?, last_seen_utc = ? WHERE entity_id = ?"
    )
      .bind(nowIso, nowIso, updatedRow.entity_id)
      .run();

    await settleDailyBudget(env.RADAR_DB, {
      dayUtc,
      reservedUsd: ESTIMATED_DEEP_DIVE_RESERVE_USD,
      actualUsd: actualCostUsd,
      incrementDeepDive: true,
      nowIso,
    });

    // Dispatch S2_ALERT / S3_UPGRADE_TRIGGER push alerts to Telegram when configured
    if (
      upgradeEvaluation.severity === "S3_UPGRADE_TRIGGER" ||
      upgradeEvaluation.severity === "S2_ALERT" ||
      payload.reply_chat_id
    ) {
      await sendRadarPushAlert(
        env,
        {
          severity: upgradeEvaluation.severity,
          row: updatedRow,
          reason: upgradeEvaluation.reason,
          targetChatId: payload.reply_chat_id,
        },
        fetchImpl
      );
    }

    return {
      severity: upgradeEvaluation.severity,
      status_badge: updatedRow.status_badge,
    };
  });

  return {
    status: "COMPLETED",
    entity_id: verdict.entity_id,
    interaction_id: interactionId,
    verdict,
    severity: finalized.severity,
    status_badge: finalized.status_badge,
    actual_cost_usd: actualCostUsd,
  };
}

export class RadarDeepDiveWorkflow extends WorkflowEntrypoint<RadarEnv, DeepDiveWorkflowPayload> {
  async run(
    event: WorkflowEvent<DeepDiveWorkflowPayload>,
    step: WorkflowStep
  ): Promise<DeepDiveWorkflowResult> {
    return runDeepDiveWorkflowCore(this.env, event.payload, step);
  }
}
