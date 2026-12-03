"""Read-only MCP tools for the same runs exposed by the REST API."""

from contextlib import asynccontextmanager
import os
from typing import Annotated, Literal

from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, JsonValue
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from backend.services import agent_runs

MCP_PATH = "/api/mcp"
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
_READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)
_RunId = Annotated[str, Field(min_length=1, max_length=128, description="Run ID returned by Agentic ML Studio")]


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    stage: str
    last_seq: int
    created_at: str
    updated_at: str


class RunSummary(BaseModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    model_id: str | None = None
    evaluation_scope: Literal["holdout"] | None = None
    metrics: dict[str, JsonValue] | None = None


async def _read_run(run_id: str) -> dict:
    try:
        return await run_in_threadpool(agent_runs.get_run, run_id)
    except ValueError:
        raise ToolError("无效的 run_id") from None
    except KeyError:
        raise ToolError("未找到该建模运行") from None


def _create_server() -> FastMCP:
    hosts = [entry.strip() for entry in os.getenv("MCP_ALLOWED_HOSTS", "").split(",") if entry.strip()]
    allowed_hosts = [*_LOOPBACK_HOSTS, *(f"{host}:*" for host in _LOOPBACK_HOSTS), *hosts]
    server = FastMCP(
        "Agentic ML Studio",
        instructions="按 Vue 工作台返回的 run_id 查询建模状态和留出集评估结果。",
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=allowed_hosts,
            allowed_origins=[f"http://{host}{port}" for host in _LOOPBACK_HOSTS for port in ("", ":*")],
        ),
    )

    @server.tool(annotations=_READ_ONLY, structured_output=True)
    async def get_run_status(run_id: _RunId) -> RunStatus:
        """查询已存在的多 Agent 建模任务的当前状态和阶段。"""
        return RunStatus.model_validate(await _read_run(run_id))

    @server.tool(annotations=_READ_ONLY, structured_output=True)
    async def get_run_summary(run_id: _RunId) -> RunSummary:
        """查询建模任务及其留出集评估指标。结果在训练完成后可用。"""
        run = await _read_run(run_id)
        result = run.get("result") if run["status"] == "completed" else None
        metrics = result.get("metrics") if result else None
        return RunSummary(
            run_id=run["run_id"],
            status=run["status"],
            model_id=result.get("model_id") if result else None,
            evaluation_scope="holdout" if metrics is not None else None,
            metrics=metrics,
        )

    return server


@asynccontextmanager
async def agent_mcp_lifespan(app: FastAPI):
    server = _create_server()
    http_app = server.streamable_http_app()
    async with server.session_manager.run():
        app.state.agent_mcp_http = http_app
        try:
            yield
        finally:
            del app.state.agent_mcp_http


class _AgentMCPApp:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["method"] != "POST":
            await Response(status_code=405, headers={"Allow": "POST"})(scope, receive, send)
            return
        http_app = getattr(scope["app"].state, "agent_mcp_http", None)
        if http_app is None:
            http_app = JSONResponse({"detail": "MCP 服务尚未启动"}, status_code=503)
        await http_app(scope, receive, send)


agent_mcp_app = _AgentMCPApp()
