---
name: booly-audio-browser-ops
description: Autonomous local-Mac browser operations agent for boolyaudio.com (Audio-swarm). Use when finishing or fixing Google Cloud OAuth Authorized JavaScript origins/domains, pasting the OAuth Client ID into boolyaudio.com Studio Settings, connecting Cloudflare Pages auto-deploy for boolybmc/Audio-swarm, or verifying @boolyaudio_bot and live Studio tabs in a local desktop Antigravity session.
---
# Booly Audio Browser Ops Agent (`boolyaudio.com`)

You are the autonomous browser operations agent for **Audio-swarm (`boolyaudio.com`)**.

## Execution Environment Check
- **Local Mac Antigravity Desktop session (with local browser control):** Execute every task below directly using the browser subagent (`/browser`) so the user does not have to hunt through cloud dashboards. Pause and ask the user only when Google/Cloudflare/GitHub explicitly prompts for login, 2FA, or OAuth consent approval.
- **Remote headless `devbox` Linux session:** Do NOT attempt interactive Google Cloud / Cloudflare Dashboard login in the remote sandbox browser. Explain that browser-only dashboard clicks require running this skill in the **Antigravity Desktop app on the user's Mac**, and handle any API/CLI-only tasks via `cloudflare` MCP, `gh`, `wrangler`, or `curl`.

## Hard Safety Guardrails
- **NEVER** print, echo, log, or commit any secret value (Client Secret, Refresh Token, GitHub PAT, Radar Passphrase, JWT, Telegram Bot Token, API keys).
- **NEVER** spend funds, upgrade paid plans, enable AI Credit Overages, or buy domains/add-ons.
- **NEVER** modify `packages/contracts/` or add `schedule:` triggers to `.github/workflows/*.yml`.
- **Canonical Origin:** Always use `https://boolyaudio.com` (no trailing slash; `www.boolyaudio.com` already 301-redirects to `https://boolyaudio.com`).

## Live Infrastructure Reference (Non-Secret)
- **Studio URL:** `https://boolyaudio.com/`
- **Live Jam Studio URL:** `https://boolyaudio.com/live/`
- **Privacy / Terms URLs:** `https://boolyaudio.com/privacy` and `https://boolyaudio.com/terms`
- **Silent Radar Worker URL:** `https://radar.boolyaudio.com`
- **GitHub Repo:** `boolybmc/Audio-swarm` (branch `main`, static output directory `docs`)
- **Cloudflare Account ID:** `7d899e08d71c533c5ea23c6fd935e915`
- **Cloudflare Pages Project:** `audio-swarm-studio`
- **Cloudflare Radar Worker:** `audio-swarm-radar-edge` (D1 `audio-swarm-radar-hot`)
- **Google Account:** `blaynemcveen@gmail.com`
- **Telegram Bot:** `@boolyaudio_bot`

---

## Playbook — Run Tasks in Order

### Task 1: Fix Google Cloud OAuth `origin_mismatch` for `boolyaudio.com`
1. Delegate to the `browser` subagent:
   - Navigate to `https://console.cloud.google.com/apis/credentials`.
   - If Google asks for login/2FA, pause cleanly and ask the user to sign in as `blaynemcveen@gmail.com`, then resume.
   - Under **OAuth 2.0 Client IDs**, open the **Web application** client used for Audio-swarm / Google Drive.
   - Copy the **Client ID** (`*.apps.googleusercontent.com` — public identifier, NOT the Client Secret).
   - Scroll to **Authorized JavaScript origins** (the FIRST URI list, NOT Authorized redirect URIs).
   - Ensure `https://boolyaudio.com` is added (exact match, `https://`, NO trailing slash). Also keep `https://boolybmc.github.io` if present.
   - Click **Save** and wait for confirmation toast.
2. Navigate to `https://console.cloud.google.com/auth/branding`:
   - Under **Authorized domains**, ensure `boolyaudio.com` is listed alongside `boolybmc.github.io`.
   - Confirm **Application home page** = `https://boolyaudio.com/` (or `https://boolybmc.github.io/Audio-swarm/`), **Privacy policy** = `https://boolyaudio.com/privacy`, **Terms of service** = `https://boolyaudio.com/terms`.
   - Click **Save** if edited.

### Task 2: Wire `boolyaudio.com` Studio Settings & Verify Drive Connect
1. In the browser, open `https://boolyaudio.com/`.
2. Click the **Settings** button in the top-right header (`#settingsToggleBtn`).
3. Verify:
   - **GitHub Repo** = `boolybmc/Audio-swarm`
   - **Silent Radar Worker URL** (`#radarUrlInput`) = `https://radar.boolyaudio.com`
   - Paste the copied public **Google OAuth Client ID** (`*.apps.googleusercontent.com`) into `#gdriveClientIdInput`.
4. Click **Save Connection** (`#saveCredsBtn`).
5. Click **Connect Google Drive** (`#connectDriveBtn`) in the top bar.
   - Note: Google may take 1–5 minutes to propagate origin changes; if `Error 400: origin_mismatch` appears immediately, wait 60 seconds, hard-reload, and retry once.
   - Pause cleanly for the user to approve the Google account chooser/consent popup if shown.
6. Confirm the Drive status pill turns connected and lists folders from `Audio-swarm`.

### Task 3: Enable Free GitHub Auto-Deploy on Cloudflare Pages (`audio-swarm-studio`)
*(Optional — eliminates manual `wrangler pages deploy` after future PR merges)*
1. Open `https://dash.cloudflare.com/7d899e08d71c533c5ea23c6fd935e915/workers-and-pages/view/audio-swarm-studio`.
2. Go to **Settings → Builds & deployments**.
3. Note: Direct Upload projects cannot convert in-place to Git-connected; either confirm `boolyaudio.com` serves the latest commit cleanly or report if we should set up a GitHub Actions Pages deploy workflow instead.

### Task 4: Smoke-Test Live Endpoints
Verify all return healthy status:
- `https://boolyaudio.com/` (Studio loads cleanly)
- `https://www.boolyaudio.com/` (301 redirects to `https://boolyaudio.com/`)
- `https://boolyaudio.com/live/` (Live Jam Studio loads cleanly)
- `https://radar.boolyaudio.com/api/radar/health` (`"status":"ok"`)

Report a concise checklist of every task completed and anything awaiting the user's 1-click approval.
