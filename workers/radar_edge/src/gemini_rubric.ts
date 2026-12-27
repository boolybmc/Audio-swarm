import {
  DossierVerdictSchema,
  RADAR_CATEGORIES,
  type DeepDiveWorkflowPayload,
  type DossierVerdict,
} from "./types";
import type { GeminiUsageTokens } from "./leaderboard";

export const GEMINI_INTERACTIONS_API_URL =
  "https://generativelanguage.googleapis.com/v1beta/interactions";
export const GEMINI_API_REVISION = "2026-05-20";
export const GEMINI_TRIAGE_MODEL = "gemini-3.5-flash-lite";
export const GEMINI_CHAT_FALLBACK_MODEL = "gemini-3.5-flash";
export const GEMINI_DEEP_DIVE_MODEL = "gemini-4-neon";

/**
 * Polymorphic `response_format` JSON Schema matching `DossierVerdictSchema`.
 */
export const DOSSIER_VERDICT_JSON_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: [
    "entity_id",
    "model_name",
    "org_or_author",
    "category",
    "source_url",
    "repo_url",
    "license",
    "is_noncommercial",
    "dataset_license_notice",
    "quality_score",
    "l4_fit_score",
    "license_score",
    "velocity_score",
    "vram_gb",
    "sample_rate_hz",
    "audio_swarm_fit_summary",
    "benchmark_evidence",
    "integration_risks",
    "recommended_action",
  ],
  properties: {
    entity_id: { type: "string" },
    model_name: { type: "string" },
    org_or_author: { type: "string" },
    category: { type: "string", enum: [...RADAR_CATEGORIES] },
    source_url: { type: "string" },
    repo_url: { type: "string" },
    license: { type: "string" },
    is_noncommercial: { type: "boolean" },
    dataset_license_notice: { type: "string" },
    quality_score: { type: "number", minimum: 0, maximum: 100 },
    l4_fit_score: { type: "number", minimum: 0, maximum: 100 },
    license_score: { type: "number", minimum: 0, maximum: 100 },
    velocity_score: { type: "number", minimum: 0, maximum: 100 },
    vram_gb: { type: "number", minimum: 0, maximum: 512 },
    sample_rate_hz: { type: "integer", minimum: 8000, maximum: 192000 },
    audio_swarm_fit_summary: { type: "string" },
    benchmark_evidence: { type: "array", items: { type: "string" } },
    integration_risks: { type: "array", items: { type: "string" } },
    recommended_action: {
      type: "string",
      enum: ["UPGRADE_NOW", "WATCHLIST", "PRIVATE_DJ_PREP_ONLY", "SKIP"],
    },
  },
} as const;

const RUBRIC_CORE = `
# AUDIO-SWARM $0/MONTH CLOUD NEURAL AUDIO & DJ-PREP EVALUATION RUBRIC (V2.2 — DEC 2026)

You are the Chief Audio ML Research Auditor for Audio-swarm (https://github.com/boolybmc/Audio-swarm), a 100% cloud-executed, $0/month multi-agent neural audio re-synthesis, multimodal production Hive Mind, and Serato/djay club DJ-prep platform specializing in UK Garage (130-136 BPM, 56-64% swing), Speed Garage (132-138 BPM), Bassline (136-142 BPM), and Tech House (125-131 BPM).

Your mission is to perform an uncompromising, evidence-backed deep-dive technical and licensing audit of a newly spotted or silent-released audio AI model, checkpoint, paper-with-code, or DSP/neural mixing system, and emit a strict JSON DossierVerdict grounded in primary documentation, model cards, repository code, weight file manifests, and quantitative benchmarks.

## 1. HARD INFRASTRUCTURE & $0/MONTH FREE-TIER CONSTRAINTS
Audio-swarm executes heavy GPU inference exclusively on Modal Starter ($30/month free credits with a $28.00/month hard soft-cap circuit breaker):
- Primary GPU target: NVIDIA L4 (24 GB VRAM, Ada Lovelace FP16/BF16, ~$0.80/hr).
- Hard container guardrails: scaledown_window=15s, max_containers=2, timeout=600s, startup_timeout=300s, zero region pinning, zero shared endpoints, zero sandboxes.
- Model weight persistence: Modal Volume v2 mounted at /models_cache. Checkpoints larger than 18 GB on disk or requiring >20 GB active inference VRAM (at fp16/bf16) suffer heavy cold-start and OOM penalties.
- Secondary zero-cost compute: Kaggle Free T4x2 (30 hrs/week for LoRA/LoKr fine-tuning), Hugging Face ZeroGPU (short previews), and GitHub Actions ubuntu-24.04 CPU runners (for DSP physics, Beat This!, symbolic MIDI, Club Mid/Side Mastering, and Serato GEOB tag injection).
- Strictly banned dependencies across the entire repository: madmom, tensorflow, crepe, paddlepaddle, yt-dlp, chromadb, pedalboard.HighpassFilter, pedalboard.Limiter. Any candidate requiring TensorFlow or PaddlePaddle as a hard runtime dependency must have its L4 Fit score penalized by at least 35 points and flagged in integration_risks.

## 2. CLUB AUDIO PHYSICS & PRODUCTION STANDARDS
Every Audio-swarm output must satisfy club PA physics before Serato/djay export:
- Native sample rate preference: 48,000 Hz stereo (24-bit PCM AIFF master + 320 kbps CBR MP3 preview). 44,100 Hz models require high-quality sinc resampling (slight quality penalty if high-frequency transient smearing occurs). 24 kHz or 16 kHz full-mix models are unsuitable for main club output (acceptable ONLY for isolated speech/vocal restoration or MIR feature extraction when paired with a 48 kHz super-resolution or full-band pipeline).
- Sub-bass integrity: 28 Hz Linkwitz-Riley 4th-order high-pass filter, <130 Hz Mid/Side mono summing (sub_mono_correlation_120hz >= 0.85), integrated loudness target -8.9 LUFS (+/- 0.8 dB), true peak ceiling <= -1.0 dBTP via clean brickwall limiting.
- Beat grid and groove fidelity: transient sharpness on 2-step UKG snares, swung hi-hat microtiming, zero metallic phase smearing, zero vocal bleed on instrumentals, and zero timid remixes (CLAP2 anchor similarity > 0.94 indicates under-transformed output).

## 3. COMPOSITE SCORING FORMULA & WEIGHTS
Composite = 0.40 * quality_score + 0.25 * l4_fit_score + 0.20 * license_score + 0.15 * velocity_score
Commercial Upgrade Trigger Policy:
- delta_vs_incumbent >= +3.0 points
- license_score >= 72
- l4_fit_score >= 80
- is_noncommercial MUST be false (CC-BY-NC or research-only weights are STRICTLY forbidden from triggering commercial S3_UPGRADE_TRIGGER and MUST receive recommended_action="PRIVATE_DJ_PREP_ONLY").
`.trim();

const CATEGORY_RUBRIC_SECTIONS = [
  `## CATEGORY 1: Full-Song Gen (Incumbent: ACE-Step 1.5 XL Turbo [MIT, 93.70])
Evaluate full-track neural generation, audio-to-audio cover/remix conditioning, LoKr/LoRA fine-tuning efficiency, partial-song retake control, and SCAPs structured caption adherence.
- 95-100 Quality: Native 48 kHz stereo, >= 3 minute coherent verse-build-drop-outro structure, crisp club transients, strong audio-to-audio remix fidelity without metallic ringing, prompt adherence across tempo/key/groove.
- 85-94 Quality: Strong 44.1-48 kHz musicality and arrangement control, minor stereo imaging softness or occasional vocal diction artifacts, solid LoRA/LoKr fine-tuning ecosystem.
- 70-84 Quality: Usable loop or 30-90s sketch quality, requires heavy external mastering or stem surgery to reach club standard.
- <70 Quality: Low sample rate (<32 kHz), noticeable phase artifacts, weak beat-grid stability, or non-reproducible weights.
- L4 Fit Scoring: 95-100 if <= 10 GB VRAM & < 30s generation for 3-min track on L4; 85-94 if 10-16 GB VRAM & < 90s; 70-84 if 16-21 GB VRAM or slow autoregressive decoding; < 60 if > 22 GB VRAM, multi-GPU mandatory, or API-only closed weights.
- Commercial Benchmark Reference: YuE2 exhibits high musicality but is quarantined under CC-BY-NC-4.0 (license_score <= 25, is_noncommercial=true, recommended_action=PRIVATE_DJ_PREP_ONLY).`,

  `## CATEGORY 2: Stem Sep (Incumbent: BS-RoFormer + HTDemucs FT [MIT, 85.50]; Upgrade Benchmark: SubRoformer 48k [MIT, 91.65])
Evaluate source separation SDR/cSDR/uSDR across vocals, drums, bass, and other stems, dereverb cleanliness, native 48 kHz single-pass throughput, and bleed suppression on dense club mixes.
- 95-100 Quality: Single-pass native 48 kHz >= 4 stems with vocal SDR > 11.5 dB, instrumental bleed suppression superior to cascaded BS-RoFormer + HTDemucs FT, crisp transient preservation on drums/hi-hats, zero phase cancellation on mono sub-bass.
- 88-94 Quality: Strong single-pass 48 kHz or two-pass 44.1 kHz separation (e.g. SubRoformer 48k, BS-RoFormer ep317), reliable vocal/inst and 4-stem splits with low ringing.
- 75-87 Quality: Solid legacy Demucs/MDX-Net quality, minor vocal bleed or cymbal metallic shimmer on loud -7 LUFS club masters.
- L4 Fit Scoring: 90-100 if <= 8 GB VRAM & < 15s for a 4-min track on L4 with PyTorch/ONNX; 80-89 if 8-14 GB VRAM & < 45s; < 75 if multi-pass slow inference or non-standard CUDA kernels.
- Dataset & License Hygiene: Explicitly distinguish code/weight license (MIT/Apache-2.0) from upstream training dataset restrictions (e.g. MUSDB18-HQ research dataset notice must be recorded verbatim in dataset_license_notice). Models like Meta DeFormer-M (12-stem, CC-BY-NC-4.0) MUST be marked is_noncommercial=true and recommended_action=PRIVATE_DJ_PREP_ONLY.`,

  `## CATEGORY 3: Live / Layer (Incumbent: Magenta RT3 [Apache-2.0, 92.20])
Evaluate real-time or phase-locked neural stem layering, harmonic/rhythm mirror conditioning, interactive accompaniment generation (drums, bass, bass_and_drums, other), and tight beat-grid synchronization.
- 90-100 Quality: Zero drift over 64+ bars, tight harmonic lock to Camelot key, complementary groove pocket without stepping on the anchor track kick/sub, clean 48 kHz output.
- 80-89 Quality: High creative texture and style responsiveness, occasional transient drift requiring rubberband R3 stem grid-lock post-processing.
- L4 Fit Scoring: 90-100 for JAX/PyTorch single-L4 <= 14 GB VRAM streaming/chunked inference; penalize API-only closed systems (e.g. Flow Music / Lyria 4 external web workflow receives L4 Fit <= 50 since it cannot execute inside Modal L4 headless containers).`,

  `## CATEGORY 4: Inpaint / Edit (Incumbent: Stable Audio 3 Inpaint [Stability-Community, 87.60]; Vocal Restore: LavaSR v2 [Apache-2.0, 93.70])
Evaluate bar-accurate masked audio inpainting, transition/bridge regeneration, partial-song retakes, and targeted bandwidth/vocal stem restoration (such as LavaSR v2 operating exclusively on isolated vocal stems at <500 MB VRAM).
- 90-100 Quality: Seamless crossfade boundaries at bar markers, consistent timbre/loudness with surrounding mix, zero boundary clicks, high spectral restoration fidelity on muffled acapellas without introducing sibilance or harmonic distortion.
- 80-89 Quality: Reliable masked edits or super-resolution with minor tonal shift requiring post-EQ matching.
- Safety & Domain Guardrails: Flag whether a restoration/super-res model is vocal-only (must NEVER be applied to full club mixes due to sub-bass phase distortion or drum transient smearing).`,

  `## CATEGORY 5: Mix / Master (Incumbent: Matchering 2.0 + Club M/S [86.10]; Upgrade Benchmark: StemFX + MultiAFx [Apache-2.0, 93.85])
Evaluate neural mixing FX transfer, differentiable audio effects chains (MultiAFx), per-stem style embeddings (StemFX across drums, bass, vocals, other), automatic loudness/dynamics matching, and transparent club mastering.
- 90-100 Quality: Predicts human-readable, auditable FX parameters (EQ shelves/bells, compression ratio/threshold/attack/release, saturation drive, stereo width with strict 0.0 mono width on sub-bass), delivers consistent club punch and spectral translation without pumping or clipping.
- 80-89 Quality: Strong reference EQ/RMS matching or black-box neural mastering with good tonal balance.
- L4 Fit Scoring: 95-100 if CPU-capable or < 4 GB VRAM on L4 with < 10s latency; penalize black-box models that violate <130 Hz mono phase coherence or emit clipped inter-sample peaks above -1.0 dBTP.`,

  `## CATEGORY 6: MIR / Critic (Incumbent: CLAP v1 + BeatThis [88.05]; Upgrade Benchmark: CLAP2-L [Apache-2.0, 94.90] + Audiobox Aesthetics [CC-BY-4.0])
Evaluate audio-text dual encoders, anchor-vs-remix transformation similarity calibration, beat/downbeat detection, key/chord/swing extraction, aesthetic scoring (CE/CU/PC/PQ), and audio captioning (SCAPs).
- 90-100 Quality: High correlation with human producer ratings, native 48 kHz audio ingestion, reliable detection of timid remixes (anchor similarity > 0.94), vocal bleed, metallic artifacts, and rhythmic groove errors; strong zero-shot genre/mood separation across UKG/Speed Garage/Bassline/Tech House.
- L4 Fit Scoring: 90-100 if <= 4 GB VRAM or fast CPU ONNX inference (< 5s per full track).`,

  `## CATEGORY 7: Symbolic / MIDI (Incumbent: Symbolic Music Skill CPU [MIT, 89.20])
Evaluate audio-to-MIDI transcription (polyphonic drums, bassline pitch bends, chord stabs, vocal melody), symbolic arrangement generation, groove/swing MIDI extraction, and Serato/DAW clip compatibility.
- 90-100 Quality: Accurate polyphonic note onset/offset F1 > 90% on dense electronic/club mixes, clean bass pitch-bend capture, quantized yet swing-preserving MIDI export.
- License Quarantine: Non-commercial transcription models such as MuScriptor (CC-BY-NC-4.0) MUST be marked is_noncommercial=true, license_score <= 25, and recommended_action=PRIVATE_DJ_PREP_ONLY.`,
] as const;

const LICENSE_AND_VERIFICATION_RUBRIC = `
## 4. STRICT LICENSE SCORING MATRIX (0-100)
- 95-100: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC with clean commercial-safe training provenance and open weights.
- 82-94: MIT / Apache-2.0 / CC-BY-4.0 weights with minor attribution requirements or upstream research dataset notice (e.g., MUSDB18-HQ notice for SubRoformer, CC-BY-4.0 for Audiobox Aesthetics). Always populate dataset_license_notice accurately.
- 72-81: Permissive commercial community licenses with revenue thresholds (e.g., Stability AI Community License for <$1M revenue, Llama-style commercial community terms) or dual GPL/LGPL where CLI subprocess isolation preserves compliance.
- 45-71: Proprietary API-only services (non-self-hostable on Modal L4), unclear/missing LICENSE file, or restrictive commercial riders requiring manual legal sign-off. Cannot trigger automatic S3_UPGRADE_TRIGGER because license_score < 72.
- 0-30: ANY Non-Commercial license (CC-BY-NC-4.0, CC-BY-NC-SA, CC-BY-NC-ND, Academic/Research-Only, Non-Commercial Weights). MUST set is_noncommercial=true and recommended_action="PRIVATE_DJ_PREP_ONLY" (or "SKIP" if low quality).

## 5. VELOCITY & SILENT-RELEASE SIGNAL SCORING (0-100)
- 90-100: Fresh release (< 14 days), verified real weight files (.safetensors / .ckpt / .gguf) on Hugging Face or ModelScope, active GitHub commits, reproducible inference code, or verified MVSEP / benchmark jump even with < 50 likes (silent weight release!).
- 75-89: Active maintenance, clear evaluation metrics, growing community replication or benchmark leaderboard entry.
- 50-74: Mature stable baseline or paper with partial code release.
- 0-49: Vaporware paper without weights/code, broken/404 repository, spoofed timestamp, or unverified marketing claims with zero reproducible checkpoints.

## 6. ANTI-HALLUCINATION & EVIDENCE VERIFICATION PROTOCOL
1. Use url_context and google_search to inspect the actual model card, README, LICENSE file, config.json, and weight manifests whenever accessible.
2. NEVER invent benchmark numbers (SDR, FAD, CLAP, PQ/PC/CE/CU) or VRAM measurements. If a number is not explicitly published, estimate conservatively from parameter count and architecture (e.g., 1B fp16 ~ 2.5-4 GB weights + activation headroom) and note the estimation in integration_risks.
3. Explicitly verify whether weights are downloadable (.safetensors, .ckpt, .bin, .pt, .gguf) vs gated/waitlist/API-only. If weights are not yet released, cap quality_score <= 70, l4_fit_score <= 40, and recommended_action="WATCHLIST".
4. Explicitly check for silent-weight red flags: future-dated metadata spoofing, repackaged older checkpoints with renamed files, or missing license headers.
5. Check exact compatibility with Audio-swarm's Python 3.12 + PyTorch 2.x + Modal L4 + Volume v2 /models_cache architecture, noting whether an additive pip layer is sufficient or if conflicting CUDA/torch pins break existing cached images.
6. Keep audio_swarm_fit_summary crisp, producer-focused, and actionable (2-4 sentences explaining concrete impact on UKG / Speed Garage / Bassline / Tech House workflows).
7. Populate benchmark_evidence with 2-5 concise, verifiable bullets citing specific metrics, sample rates, parameter counts, or dataset provenance.
8. Populate integration_risks with 1-4 concrete engineering or legal risks (VRAM overhead, cold-start size, dataset license review, vocal-only constraint, dependency conflicts).
9. Return ONLY a single valid JSON object conforming strictly to the DossierVerdict schema. No markdown fences or prose outside the JSON payload.
`.trim();

/**
 * Static >= 4,096-token Audio-swarm evaluation rubric prefix placed verbatim at the start
 * of every Gemini 4 Neon Extra High Flex request to maximize 95% implicit prefix caching.
 */
export const AUDIO_SWARM_STATIC_RUBRIC_PREFIX: string = [
  RUBRIC_CORE,
  ...CATEGORY_RUBRIC_SECTIONS,
  LICENSE_AND_VERIFICATION_RUBRIC,
  `## 7. AUDIO-SWARM INTEGRATION CHECKLIST & REFERENCE ARCHITECTURE SNAPSHOT
- Frozen Contracts: packages/contracts/models.py is STRICTLY FROZEN; new model adapters MUST return standard Audio-swarm telemetry dicts or extend worker/orchestrator adapters without breaking Pydantic v2 schema fields.
- Modal Worker Architecture (packages/workers/modal_worker.py):
  * synth_image: PyTorch 2.x CUDA base + httpx + ACE-Step 1.5 XL Turbo / ACE-Music V1 Flash / StemFX / LavaSR bridges.
  * surgery_image: audio-separator[gpu] + onnxruntime-gpu + audioread/librosa/einops/rotary-embedding-torch/ml-collections for BS-RoFormer, HTDemucs FT, and SubRoformer 48k.
  * mrt3_image: JAX/Flax isolated image for Magenta RT3 phase-locked layering.
  * music_skill_image: CPU-only $0 GPU symbolic composition + MIDI/stem export.
- Warmup & Volume Cache: /models_cache subdirectories include /models_cache/roformer, /models_cache/subroformer, /models_cache/acestep_v15_xl_turbo, /models_cache/ace_music_v1_flash, /models_cache/mrt3, /models_cache/stemfx, /models_cache/lavasr, and /models_cache/loras.
- Mastering Chain Order: Optional Pre-Clean Vocal Bleed (BS-RoFormer/SubRoformer) -> Neural Synth / Layering / Inpaint -> Optional LavaSR v2 (ISOLATED VOCAL STEM ONLY, never full mix) -> Optional StemFX + MultiAFx 4-stem mixing FX transfer -> Optional Matchering 2.0 weighted Sound Cluster EQ/dynamics match -> Club Mid/Side Mastering (28 Hz LR4 HPF, <130 Hz M/S mono, Rubberband R3 stem grid lock, BrickwallLimiter at -1.0 dBTP / -8.9 LUFS) -> Serato GEOB Markers2 + BeatGrid + Autotags injection (24-bit AIFF + 320k MP3) -> Google Drive BYOS upload.
- Adversarial Critic Stack (packages/orchestrator/adversarial_critic.py): MuseCritic critique-before-score reasoning + 5 harsh club axes (groove_pocket, transformation_originality, mix_artifact_audit, arrangement_energy_arc, dj_playability) + Audiobox Aesthetics (CE, CU, PC, PQ, CC-BY-4.0) + CLAP2-L anchor/text similarity + Producer Keep/Kill Taste Memory.
- Upgrade Decision Thresholds: Recommend UPGRADE_NOW only when the candidate delivers a clear >= +3.0 composite gain over the active incumbent, fits inside Modal L4 24 GB VRAM (l4_fit_score >= 80), and holds a commercial-safe license (license_score >= 72, is_noncommercial=false). Recommend PRIVATE_DJ_PREP_ONLY for high-quality CC-BY-NC breakthroughs (quarantined behind allow_noncommercial_private_prep=False). Recommend WATCHLIST for promising papers without weights or models with < +3.0 gain. Recommend SKIP for low-quality, low-sample-rate, broken, or redundant checkpoints.

## 8. CLUB GENRE TARGET PROFILES, DSP GATES & BENCHMARK CALIBRATION REFERENCE
To score quality_score and audio_swarm_fit_summary accurately across club electronic sub-genres, ground every audit against Audio-swarm's 4 core DJ-prep profiles:
- UK Garage (uk_garage): 130-136 BPM (center 132 BPM), 56-64% shuffle swing (center 60%), Camelot minor keys (e.g., 3A Bb minor, 8A A minor), skippy 2-step snare syncopation, tight clipped hi-hat ghost notes, warm FM organ/Rhodes chords, clean mono sub-bass below 120 Hz, chopped soulful vocal stabs with crisp 3-8 kHz presence and zero vocal-stem phasy ringing.
- Speed Garage (speed_garage): 132-138 BPM (center 135 BPM), 55-62% swing (center 58%), driving 4x4 kick anchored with shuffled offbeat percussion, heavy modulated Reese and warped bassline sweeps requiring clean sidechain pocket headroom, dramatic 8-bar/16-bar builds into high-impact drops without brickwall pumping.
- Bassline / UK Niche (bassline): 136-142 BPM (center 138 BPM), 52-58% swing (center 55%), aggressive FM wobble bassline with pitch-bend clarity, tight punchy claps and snappy snares, high perceived loudness (-8.5 to -9.2 LUFS) without upper-mid harshness or digital clipping above -1.0 dBTP.
- Tech House (tech_house): 125-131 BPM (center 128 BPM), 50-54% swing (center 51%), hypnotic rolling sub-bass pocket locked cleanly to 909 kick transients, wide stereo percussive tops (>250 Hz) paired with rock-solid mono sub (<130 Hz correlation >= 0.90), dry spoken vocal hooks, and clean 16-bar DJ intro/outro phrasing for Serato hotcues.

### Mandatory Audio-swarm Verification & Failure Modes Matrix
When inspecting candidate papers, model cards, Hugging Face repos, GitHub implementations, or MVSEP leaderboard submissions, explicitly audit and report every applicable failure mode in integration_risks:
1. Sample-Rate & Bandwidth Ceiling: Does the neural codec, vocoder, or spectrogram STFT operate natively at 48,000 Hz stereo? Models operating internally at 16 kHz, 22.05 kHz, 24 kHz, or 32 kHz cannot preserve club hi-hat air (12-18 kHz) on large PA rigs and must be penalized in quality_score unless scoped strictly to isolated vocal/speech restoration (like LavaSR v2) or MIR feature extraction.
2. Mono Sub-Bass Phase Integrity: Does stereo diffusion, stereo separation, or neural mixing preserve phase coherence below 130 Hz? Models that decorrelate sub-bass frequencies cause destructive cancellation on mono club subwoofers.
3. Transient & Groove Fidelity: Check whether flow-matching/diffusion step counts (e.g., 8-step turbo vs 50-step ODE) soften kick/snare attack transients or drift off the Beat This! downbeat grid over 3-5 minute tracks.
4. Stem Bleed & Dereverb Cleanliness: For Stem Sep candidates, inspect vocal SDR, instrumental bleed suppression, cymbal ringing, and drum bleed on dense mastered electronic tracks — not solely acoustic MUSDB18 stems.
5. Audio-to-Audio Transformation Range: For Full-Song Gen and Inpaint/Edit models, inspect whether conditioning strength (remix_strength 0.25-0.92) supports meaningful rhythmic/timbral re-synthesis rather than timid near-copies (CLAP2 anchor similarity > 0.94) or incoherent drift.
6. Per-Stem FX Auditability: For Mix / Master models, prefer differentiable or parametric FX chains (MultiAFx/StemFX style EQ, dynamics, saturation, stereo width) whose predicted parameters can be logged, bounded (e.g., forcing bass width=0.0), and audited before Matchering 2.0 and Club Mid/Side Mastering.
7. Licensing & Dataset Provenance Separation: Always check BOTH repository LICENSE (code) AND model card / checkpoint license (weights) AND training corpus terms (e.g., MUSDB18-HQ, MTG-Jamendo, MusicCaps, FMA, proprietary catalog). Flag any mismatch between GitHub MIT code and Hugging Face CC-BY-NC-4.0 weights immediately — when code is MIT but weights are CC-BY-NC, the model MUST still be classified as is_noncommercial=true and recommended_action="PRIVATE_DJ_PREP_ONLY".
8. Modal L4 Cold-Start & Storage Footprint: Evaluate total checkpoint download size into Modal Volume v2 /models_cache, container boot time against startup_timeout=300s, single-request latency against timeout=600s, peak VRAM in BF16/FP16 against L4 24 GB VRAM (target <= 18 GB peak to leave safe activation headroom), and Python 3.12 / PyTorch 2.x wheel availability without compiling fragile custom CUDA extensions at cold start.
9. Silent-Release Verification Rigor: When evaluating an HF_SILENT_WEIGHT candidate (<50 likes with fresh .safetensors/.ckpt/.gguf uploads), verify whether the author/org has legitimate research provenance, inspect config.json architecture keys and tensor shard sizes, verify that inference code exists and runs cleanly without missing private tokens, and explicitly penalize unverified wrappers or renamed legacy checkpoints.
10. Reproducible Benchmark Grounding: Distinguish quantitative benchmarks verified directly from model cards, papers, or MVSEP leaderboards (cite exact SDR, FAD, CLAP, PQ/PC/CE/CU, RTF, or parameter counts in benchmark_evidence) from qualitative listening impressions or unverified marketing claims. Never fabricate metrics when primary documentation omits them.`,
].join("\n\n");

export function estimateTokenCount(text: string): number {
  // Conservative estimate (~4 chars per token for technical English/markdown)
  return Math.ceil(text.length / 4);
}

export interface GeminiDeepDiveRequestPayload {
  model: string;
  service_tier: "flex";
  background: true;
  input: string;
  tools: Array<{ type: "url_context" } | { type: "google_search" }>;
  generation_config: {
    thinking_level: "xhigh";
    max_output_tokens: 65536;
  };
  response_format: {
    type: "text";
    mime_type: "application/json";
    schema: typeof DOSSIER_VERDICT_JSON_SCHEMA;
  };
}

/**
 * Builds the exact Gemini Interactions API v1beta payload for Gemini 4 Neon Extra High Flex:
 * - model: "gemini-4-neon"
 * - service_tier: "flex"
 * - background: true
 * - generation_config: { thinking_level: "xhigh", max_output_tokens: 65536 }
 * - ZERO temperature / top_p / top_k
 * - ZERO explicit cachedContents
 * - Static >= 4,096-token rubric prefix placed first for 95% implicit caching
 * - tools: [{ type: "url_context" }, { type: "google_search" }]
 * - Polymorphic response_format enforcing DossierVerdict JSON schema
 */
export function buildDeepDiveInteractionRequest(
  candidate: DeepDiveWorkflowPayload
): GeminiDeepDiveRequestPayload {
  const dynamicCandidateSection = [
    "---",
    "## CANDIDATE UNDER AUDIT",
    `entity_id: ${candidate.entity_id}`,
    `title: ${candidate.title}`,
    `source_name: ${candidate.source_name}`,
    `source_url: ${candidate.source_url}`,
    `category_hint: ${candidate.category_hint || "determine best fit from the 7 categories"}`,
    `is_silent_weight: ${candidate.is_silent_weight ? "true" : "false"}`,
    `initial_signal_summary: ${candidate.summary || "Audit primary URL, model card, weights, benchmarks, and license."}`,
    "Perform the full audit using url_context and google_search, then output ONLY the strict DossierVerdict JSON.",
  ].join("\n");

  return {
    model: GEMINI_DEEP_DIVE_MODEL,
    service_tier: "flex",
    background: true,
    input: `${AUDIO_SWARM_STATIC_RUBRIC_PREFIX}\n\n${dynamicCandidateSection}`,
    tools: [{ type: "url_context" }, { type: "google_search" }],
    generation_config: {
      thinking_level: "xhigh",
      max_output_tokens: 65536,
    },
    response_format: {
      type: "text",
      mime_type: "application/json",
      schema: DOSSIER_VERDICT_JSON_SCHEMA,
    },
  };
}

export interface InteractionStepContentItem {
  type?: string;
  text?: string;
}

export interface InteractionStep {
  type?: string;
  role?: string;
  content?: InteractionStepContentItem[] | string;
}

export interface GeminiInteractionResponse {
  id?: string;
  status?: string;
  steps?: InteractionStep[];
  // Legacy field intentionally NOT used for extraction per Gemini Interactions API spec
  outputs?: Array<Record<string, string | number | boolean | null>>;
  usage?: {
    total_input_tokens?: number;
    cached_tokens?: number;
    cached_input_tokens?: number;
    input_tokens?: number;
    total_output_tokens?: number;
    output_tokens?: number;
    total_thought_tokens?: number;
    thinking_tokens?: number;
  };
  error?: { message?: string; code?: number | string };
}

/**
 * Extracts assistant output text STRICTLY from the `steps` array (`model_output` steps),
 * NEVER reading legacy `outputs`.
 */
export function extractTextFromInteractionSteps(
  interaction: GeminiInteractionResponse
): string | null {
  if (!Array.isArray(interaction.steps) || interaction.steps.length === 0) {
    return null;
  }

  const textChunks: string[] = [];
  for (const step of interaction.steps) {
    if (!step || typeof step !== "object") continue;
    const isModelOutput =
      step.type === "model_output" || (step.type === undefined && step.role === "model");
    if (!isModelOutput) continue;

    if (typeof step.content === "string" && step.content.trim()) {
      textChunks.push(step.content.trim());
      continue;
    }

    if (Array.isArray(step.content)) {
      for (const item of step.content) {
        if (item && item.type === "text" && typeof item.text === "string" && item.text.trim()) {
          textChunks.push(item.text.trim());
        }
      }
    }
  }

  if (textChunks.length === 0) {
    return null;
  }
  return textChunks[textChunks.length - 1] ?? null;
}

export function parseDossierVerdictFromInteraction(
  interaction: GeminiInteractionResponse
): DossierVerdict {
  const rawText = extractTextFromInteractionSteps(interaction);
  if (!rawText) {
    throw new Error("No model_output text found in Gemini interaction `steps` array.");
  }
  const cleaned = rawText
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
  const parsed: unknown = JSON.parse(cleaned);
  return DossierVerdictSchema.parse(parsed);
}

export function extractUsageTokens(interaction: GeminiInteractionResponse): GeminiUsageTokens {
  const usage = interaction.usage ?? {};
  const totalIn = Number(usage.total_input_tokens ?? usage.input_tokens ?? 0);
  const cachedIn = Number(usage.cached_tokens ?? usage.cached_input_tokens ?? 0);
  const freshIn = Math.max(0, totalIn - cachedIn);
  const outTokens = Number(usage.total_output_tokens ?? usage.output_tokens ?? 0);
  const thinkTokens = Number(usage.total_thought_tokens ?? usage.thinking_tokens ?? 0);
  return {
    freshInputTokens: freshIn,
    cachedInputTokens: cachedIn,
    outputTokens: outTokens,
    thinkingTokens: thinkTokens,
  };
}
