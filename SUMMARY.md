# SUMMARY.md — Audio-swarm Latest Job Status

- **Platform Status:** `ready` (Waves 1–5 complete)
- **Compute Policy Version:** `2026.12` (`monthly_hard_spend_cap_usd: $0.00`)
- **Dispatch Trigger:** Event-driven `repository_dispatch` (`new_track_ingest`) / `workflow_dispatch` via `.github/workflows/swarm_dispatch.yml` (zero cron polling)
- **Active Compute Priority:** `modal_l4` / `modal_a10g` -> `kaggle_t4x2` -> `hf_zerogpu` (`drop_preview_16bar` only) -> `manual_colab` (`pending_manual_colab`)

_No cloud swarm jobs have been dispatched yet. Trigger a run from `docs/index.html`, Google Apps Script `/Input` watcher, or GitHub Actions `workflow_dispatch` to populate live job telemetry here._
