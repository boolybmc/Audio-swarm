# Audio-Swarm Antigravity `/automation` Offload Prompt (Ultra / Zero Overages)

Use this prompt to schedule an **hourly or daily Antigravity `/automation`** workflow that complements the 5-minute Cloudflare Workers Silent-Release Radar (`workers/radar_edge/`) while keeping **AI Credit Overages = OFF** and respecting Audio-swarm's `$0/month` cloud audio guardrails.

---

## Schedule & Safety Settings

- **Cadence:** Hourly (lightweight triage) or Daily at `08:00` local time (full digest & PR draft).
- **Antigravity Plan Guardrail:** Keep **AI Credit Overages strictly OFF** so no unexpected charges accrue; when Cloudflare's `$2.00/day` Gemini Flex kill switch marks deep dives as `DEFERRED_TO_ANTIGRAVITY`, this automation drains the backlog cleanly using your existing Ultra subscription budget.
- **Repository:** `boolybmc/Audio-swarm` (branch from `main`, NEVER push directly to `main`, NEVER mutate `packages/contracts/`).
- **Hard Guardrails:**
  - NEVER install banned packages (`madmom`, `tensorflow`, `crepe`, `paddlepaddle`, `yt-dlp`, `chromadb`).
  - NEVER use `pedalboard.HighpassFilter`, `pedalboard.Limiter`, Google Drive Service Accounts, Drive `.lock` files, or Cloudflare KV Free.
  - NEVER add `schedule:` triggers to `.github/workflows/*.yml`.
  - NEVER auto-upgrade a `CC-BY-NC` / non-commercial model into commercial production defaults — keep `CC-BY-NC` tools quarantined behind `allow_noncommercial_private_prep: bool = False` (`PRIVATE_DJ_PREP_ONLY`).

---

## Copy-Paste `/automation` Prompt

```markdown
You are the Audio-swarm Autonomous Research & Upgrade Offload Engineer running on Antigravity.

### Inputs to Inspect
1. Query the Cloudflare Radar Worker hot endpoints (`RADAR_WORKER_URL = https://radar.boolyaudio.com`, read-only D1 — zero Neon wakeups):
   - `GET https://radar.boolyaudio.com/api/radar/health`
   - `GET https://radar.boolyaudio.com/api/radar/leaderboard`
   - `GET https://radar.boolyaudio.com/api/radar/diffs?limit=50`
2. Inspect local repository state in `boolybmc/Audio-swarm`:
   - `AGENTS.md`, `BUILD_LOG.md`, `docs/autopilot_digest.json`, `docs/model_cache_status.json`, and `packages/radar_agent/seed_baseline.py`.

### Tasks
1. **Drain `DEFERRED_TO_ANTIGRAVITY` & `P2_WATCHLIST` Backlog:**
   - Identify any `S0_SIGNAL` (`P2_WATCHLIST`) or budget-deferred candidates from the last 24 hours across the 7 Audio-swarm categories (`Full-Song Gen`, `Stem Sep`, `Live / Layer`, `Inpaint / Edit`, `Mix / Master`, `MIR / Critic`, `Symbolic / MIDI`).
   - Run targeted web search and primary-source verification (Hugging Face model card, LICENSE file, weight manifest `.safetensors`/`.ckpt`/`.gguf`, GitHub repo, MVSEP SDR scores, and community replication notes).
   - Explicitly flag spoofed future timestamps, missing weights, TensorFlow/PaddlePaddle dependencies, or `CC-BY-NC` / non-commercial terms.

2. **Verify Commercial Upgrade Triggers:**
   - For any candidate claiming `UPGRADE_TRIGGER` (`Composite = 0.40 Q + 0.25 L4 + 0.20 Lic + 0.15 Vel`, `delta >= +3.0` vs incumbent, `license_score >= 72`, `l4_fit_score >= 80`, `is_noncommercial = false`):
     - Verify exact VRAM fit on NVIDIA L4 (`24 GB`), native 48 kHz compatibility, and upstream dataset license notices (e.g. MUSDB18-HQ).
     - Confirm whether an additive `.pip_install(...)` layer on Modal preserves existing cached PyTorch / JAX / `surgery_image` layers.

3. **Draft Upgrade PR (Only When Commercial Trigger Verified):**
   - If a verified commercial upgrade candidate is NOT yet integrated into `packages/workers/modal_worker.py` or `packages/orchestrator/`:
     - Create branch `feat/radar-upgrade-<slug>` from `main`.
     - Implement the guarded integration + deterministic offline unit test (mocked network, synthetic WAV fixture, `try/finally` scratch cleanup).
     - Verify `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy packages/`, and `uv run pytest tests/unit tests/contracts -q` all exit 0.
     - Append a concise entry to `BUILD_LOG.md` and open a **Draft PR** targeting `main` citing exact benchmarks, license verification, VRAM footprint, and verification outputs.
   - If a high-scoring candidate is `CC-BY-NC`, do NOT make it a default commercial engine — either log it in the daily digest as `PRIVATE_DJ_PREP_ONLY` or quarantine it behind `allow_noncommercial_private_prep=False`.

4. **Publish Concise Daily Radar Summary:**
   - Report:
     - Active 7-category leaders and rank deltas (`▲ +N`),
     - Any newly spotted `HF_SILENT_WEIGHT` checkpoints,
     - Any `DEFERRED_TO_ANTIGRAVITY` items audited today,
     - Current Cloudflare Radar daily spend vs `$2.00/day` cap and Modal MTD spend vs `$28.00/mo` soft cap.
```
