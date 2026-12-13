"""FastAPI OCI Always-Free Hub MCP Gateway with Cloudflare Zero Trust header auth."""

from __future__ import annotations

import hmac
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from packages.mcp_dj_metadata_bridge import DJMetadataBridgeMCPServer
from packages.mcp_dsp_analyzer import analyze_track
from packages.mcp_gdrive_byos import GDriveBYOSMCPServer
from packages.mcp_neural_synth import ENGINE_SPECS, NeuralSynthMCPServer
from packages.mcp_tutorial_vision import TutorialVisionMCPServer, validate_youtube_url
from packages.orchestrator.router import (
    ComputeQuotaState,
    WorkloadType,
    ZeroDollarComputeRouter,
)


class QuotaPayload(BaseModel):
    """HTTP payload representing live free-tier GPU quota state."""

    modal_spend_usd: float = Field(default=0.0, ge=0.0)
    modal_active_jobs: int = Field(default=0, ge=0)
    modal_l4_available: bool = True
    modal_a10g_available: bool = True
    kaggle_remaining_weekly_hours: float = Field(default=30.0, ge=0.0)
    hf_remaining_daily_minutes: float = Field(default=5.0, ge=0.0)


class RouteJobRequest(BaseModel):
    """Request body for `POST /jobs/route`."""

    workload: WorkloadType = "drop_preview_16bar"
    quota: QuotaPayload = Field(default_factory=QuotaPayload)


class MCPJsonRpcRequest(BaseModel):
    """JSON-RPC 2.0 request envelope for `POST /mcp`."""

    jsonrpc: str = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


def _all_mcp_tools() -> list[dict[str, str]]:
    tools: list[dict[str, str]] = []
    tools.extend(GDriveBYOSMCPServer.tool_definitions())
    tools.append(
        {
            "name": "dsp_analyze_track",
            "description": (
                "Run deterministic CPU DSP physics analysis on a local audio file and return "
                "a validated DSPAnalysisReport."
            ),
        }
    )
    tools.extend(DJMetadataBridgeMCPServer.tool_definitions())
    tools.extend(TutorialVisionMCPServer.tool_definitions())
    tools.extend(NeuralSynthMCPServer.tool_definitions())
    return tools


def create_hub_app(
    *,
    router: ZeroDollarComputeRouter | None = None,
    cf_client_id: str | None = None,
    cf_client_secret: str | None = None,
    gdrive_server: GDriveBYOSMCPServer | None = None,
    dj_server: DJMetadataBridgeMCPServer | None = None,
    vision_server: TutorialVisionMCPServer | None = None,
    synth_server: NeuralSynthMCPServer | None = None,
) -> FastAPI:
    """Create the OCI Always-Free FastAPI Hub MCP Gateway application."""
    resolved_router = router if router is not None else ZeroDollarComputeRouter()
    resolved_dj = dj_server if dj_server is not None else DJMetadataBridgeMCPServer()
    resolved_vision = vision_server if vision_server is not None else TutorialVisionMCPServer()

    expected_cf_id = (
        cf_client_id if cf_client_id is not None else os.environ.get("CF_ACCESS_CLIENT_ID")
    )
    expected_cf_secret = (
        cf_client_secret
        if cf_client_secret is not None
        else os.environ.get("CF_ACCESS_CLIENT_SECRET")
    )

    def verify_cloudflare_access(
        cf_access_client_id: str | None = Header(default=None, alias="CF-Access-Client-Id"),
        cf_access_client_secret: str | None = Header(default=None, alias="CF-Access-Client-Secret"),
    ) -> None:
        if not expected_cf_id and not expected_cf_secret:
            return
        if not cf_access_client_id or not cf_access_client_secret:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Cloudflare Access service-token headers",
            )
        id_ok = hmac.compare_digest(cf_access_client_id, expected_cf_id or "")
        secret_ok = hmac.compare_digest(cf_access_client_secret, expected_cf_secret or "")
        if not (id_ok and secret_ok):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Cloudflare Access service-token credentials",
            )

    app = FastAPI(
        title="Audio-swarm OCI Always-Free Hub MCP Gateway",
        version=resolved_router.policy.policy_version,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "audio-swarm-oci-hub",
            "policy_version": resolved_router.policy.policy_version,
            "monthly_hard_spend_cap_usd": resolved_router.policy.monthly_hard_spend_cap_usd,
        }

    @app.post("/jobs/route", dependencies=[Depends(verify_cloudflare_access)])
    def route_job(body: RouteJobRequest) -> dict[str, Any]:
        quota = ComputeQuotaState(
            modal_spend_usd=body.quota.modal_spend_usd,
            modal_active_jobs=body.quota.modal_active_jobs,
            modal_l4_available=body.quota.modal_l4_available,
            modal_a10g_available=body.quota.modal_a10g_available,
            kaggle_remaining_weekly_hours=body.quota.kaggle_remaining_weekly_hours,
            hf_remaining_daily_minutes=body.quota.hf_remaining_daily_minutes,
        )
        decision = resolved_router.route(body.workload, quota)
        return asdict(decision)

    @app.post("/mcp", dependencies=[Depends(verify_cloudflare_access)])
    def mcp_dispatch(rpc: MCPJsonRpcRequest) -> dict[str, Any]:
        if rpc.method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": rpc.id,
                "result": {"tools": _all_mcp_tools()},
            }

        if rpc.method != "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": rpc.id,
                "error": {"code": -32601, "message": f"Method not found: '{rpc.method}'"},
            }

        tool_name = str(rpc.params.get("name", ""))
        arguments = dict(rpc.params.get("arguments", {}))

        try:
            result = _dispatch_tool_call(
                tool_name,
                arguments,
                gdrive_server=gdrive_server,
                dj_server=resolved_dj,
                vision_server=resolved_vision,
                synth_server=synth_server,
            )
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": rpc.id,
                "error": {"code": -32000, "message": str(exc)},
            }

        return {
            "jsonrpc": "2.0",
            "id": rpc.id,
            "result": result,
        }

    return app


def _dispatch_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    gdrive_server: GDriveBYOSMCPServer | None,
    dj_server: DJMetadataBridgeMCPServer,
    vision_server: TutorialVisionMCPServer,
    synth_server: NeuralSynthMCPServer | None,
) -> Any:
    if tool_name == "synth_list_engines":
        if synth_server is not None:
            return {"engines": synth_server.list_engines()}
        return {"engines": [asdict(spec) for spec in ENGINE_SPECS.values()]}

    if tool_name == "tutorial_validate_youtube_url":
        url = str(arguments.get("youtube_url", ""))
        return {"canonical_url": validate_youtube_url(url)}

    if tool_name == "tutorial_extract_genre_recipe":
        return vision_server.extract_tutorial_recipe_dict(
            youtube_url=str(arguments["youtube_url"]),
            target_genre=arguments["target_genre"],
            persist=bool(arguments.get("persist", False)),
        )

    if tool_name == "dsp_analyze_track":
        report = analyze_track(Path(str(arguments["audio_path"])))
        return report.model_dump(mode="json")

    if tool_name == "dj_inspect_metadata_tags":
        return dj_server.inspect_dj_tags(Path(str(arguments["audio_path"])))

    if tool_name == "gdrive_list_input_tracks":
        if gdrive_server is None:
            raise RuntimeError("gdrive_server is not configured on this Hub instance")
        return {"tracks": gdrive_server.list_input_tracks(folder_id=arguments.get("folder_id"))}

    raise KeyError(f"Unsupported or unconfigured MCP tool: '{tool_name}'")


app = create_hub_app()
