# OCI Always-Free Hub Deployment ($0/Month)

Runs the FastAPI MCP Gateway (`packages.orchestrator.hub_gateway:app`) on an Oracle Cloud Infrastructure (OCI) Always-Free ARM Ampere A1 VM behind a Cloudflare Zero Trust Tunnel.

## Zero-Secret Setup

1. Create `deploy/oci/.env` locally on the OCI VM (never commit `.env`):
   ```bash
   CF_ACCESS_CLIENT_ID=...
   CF_ACCESS_CLIENT_SECRET=...
   CLOUDFLARE_TUNNEL_TOKEN=...
   NEON_DATABASE_URL=postgresql://...
   B2_ENDPOINT_URL=https://s3.us-west-004.backblazeb2.com
   B2_BUCKET_NAME=...
   B2_KEY_ID=...
   B2_APPLICATION_KEY=...
   GEMINI_API_KEY=...
   ```
2. Start the Hub + `cloudflared` tunnel sidecar:
   ```bash
   cd deploy/oci && docker compose up -d --build
   ```
3. Verify health locally:
   ```bash
   curl -s http://127.0.0.1:8080/health
   ```
4. Protect `https://audio-hub.<your-domain>` with a Cloudflare Zero Trust Access Service Token policy passing `CF-Access-Client-Id` and `CF-Access-Client-Secret`.
