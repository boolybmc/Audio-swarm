# AGENTS.md — $0/Month Cloud Neural Audio & DJ-Prep Platform

## Mission
100% cloud-executed, $0/month multi-agent neural audio re-synthesis, multimodal production Hive Mind, and Serato/djay DJ-prep platform (UKG, Speed Garage, Bassline, Tech House). Zero local MacBook compute load.

## Workspace Layout
- `packages/contracts/` — FROZEN Pydantic v2 state schemas & golden fixtures.
- `packages/mcp_gdrive_byos/` — OAuth2 Google Drive BYOS + B2 staging + Neon lease + scratch manager.
- `packages/mcp_dsp_analyzer/` — GPU BS-RoFormer/Demucs stems, beat_this, torchcrepe, DSP physics.
- `packages/mcp_dj_metadata_bridge/` — Serato GEOB Markers2/BeatGrid/Autotags, AIFF/WAV sanitizer, mix tools.
- `packages/club_midside_master/` — 28Hz LR4 HPF, <130Hz M/S mono, R3 stem grid lock, BrickwallLimiter.
- `packages/mcp_tutorial_vision/` — Native Gemini YouTube Agentic Video URL extractor.
- `packages/hive_mind/` — Neon Serverless Postgres + pgvector memory & reward store.
- `packages/mcp_neural_synth/` — ACE-Step 1.5 (MIT) LoKr/repaint/lego + DiffRhythm+ plugins.
- `packages/agents/` — LangGraph 5-agent swarm + Calibrated 3-Gate Critic.
- `packages/orchestrator/` — $0 Compute Router (Modal -> Kaggle CLI -> HF ZeroGPU -> Manual Colab).
- `docs/index.html` — Zero-backend static mobile control panel (GitHub API fetch only; zero audio/canvas/secrets).

## Cross-Agent Handoff Rule (`BUILD_LOG.md`)
- **START OF SESSION:** Read `BUILD_LOG.md` first to see the latest merged wave, open blockers, and next queued task.
- **END OF SESSION:** Append a concise timestamped entry to `BUILD_LOG.md` listing the agent/model used, wave/branch completed, files created/modified, exact verification command outputs, and the next wave to run.

## Exact Verification Commands (Python 3.12 + uv)
- Install Hub/CPU deps: `uv sync --group dev --group hub`
- Lint & format check: `uv run ruff check . && uv run ruff format --check .`
- Type check: `uv run mypy packages/`
- Unit & contract tests: `uv run pytest tests/unit tests/contracts -q`

## Hard Engineering Boundaries
- **ALWAYS:** Import shared models exclusively from `packages/contracts`; run ruff, mypy, and pytest before opening a PR; write deterministic offline unit tests with synthetic sine/click WAV fixtures and mocked network APIs; wipe temp scratch files in `try/finally`; update `BUILD_LOG.md`.
- **NEVER:** Mutate `packages/contracts/` without an explicit schema-bump issue; install `madmom`, `tensorflow`, `crepe`, `paddlepaddle`, `yt-dlp`, or `chromadb`; use Google Drive Service Accounts or Drive `.lock` files; use `pedalboard.HighpassFilter` or `pedalboard.Limiter`; add Web Audio API, Canvas, WebGL, or secrets to `docs/index.html`; exceed $0/month free-tier guardrails (no RunPod, no Modal Shared Endpoints, no Actions `schedule:` cron polling).
- **ASK FIRST:** Adding new Python packages outside `pyproject.toml`, raising `compute_policy.yaml` budget caps, or modifying rights attestation gates.

## Definition of Done
All targeted `pytest` acceptance predicates pass, `ruff` and `mypy` exit 0, `BUILD_LOG.md` is updated, zero secrets are committed, and the PR summary cites modified files and exact test output.
