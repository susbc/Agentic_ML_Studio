import asyncio

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
import pytest

from backend import main
from backend.main import app
from backend.mcp.server import MCP_PATH
from backend.runtime_state import RuntimeStateStore
from backend.services import agent_runs


@pytest.fixture(autouse=True)
def disable_background_scheduler(monkeypatch):
    monkeypatch.setattr(main, "start_scheduler", lambda: None)
    monkeypatch.setattr(main, "stop_scheduler", lambda: None)


def test_mcp_tools_share_run_and_project_public_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "test-key")
    store = RuntimeStateStore(tmp_path)
    monkeypatch.setattr(agent_runs, "runtime_state", store)
    run_id = "a" * 32
    timestamp = "2026-12-02T12:00:00.000+00:00"
    public_status = {
        "run_id": run_id,
        "status": "completed",
        "stage": "evaluation",
        "last_seq": 10,
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    metrics = {"accuracy": 0.9, "confusion_matrix": [[4, 1], [0, 5]]}
    store.put(agent_runs.RUN_NAMESPACE, run_id, {
        **public_status,
        "dataset_id": "b" * 32,
        "events": [],
        "result": {"model_id": "test-model", "metrics": metrics, "artifact": "/private/test-model.joblib"},
    })

    async def exercise():
        # A new lifespan must create a new MCP SDK session manager.
        for _ in range(2):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                base_url="http://127.0.0.1:8000",
                transport=httpx.ASGITransport(app=app),
                headers={"Authorization": "Bearer test-key"},
            ) as client:
                rest = await client.get(f"/api/agent-runs/{run_id}")
                assert rest.status_code == 200

                async with streamable_http_client(str(client.base_url.join(MCP_PATH)), http_client=client) as streams:
                    async with ClientSession(*streams[:2]) as session:
                        await session.initialize()
                        tools = (await session.list_tools()).tools
                        assert {tool.name for tool in tools} == {"get_run_status", "get_run_summary"}
                        assert all(tool.outputSchema and tool.annotations.readOnlyHint for tool in tools)

                        status = await session.call_tool("get_run_status", {"run_id": run_id})
                        assert status.structuredContent == public_status
                        summary = await session.call_tool("get_run_summary", {"run_id": run_id})
                        assert summary.structuredContent == {
                            "run_id": run_id,
                            "status": "completed",
                            "model_id": "test-model",
                            "evaluation_scope": "holdout",
                            "metrics": rest.json()["result"]["metrics"],
                        }
                        missing = await session.call_tool("get_run_summary", {"run_id": "c" * 32})
                        assert missing.isError

    asyncio.run(exercise())


def test_mcp_exact_path_requires_auth_and_checks_host(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "ml.example.test")

    async def exercise():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            base_url="http://127.0.0.1:8000", transport=httpx.ASGITransport(app=app),
        ) as client:
            assert (await client.post(MCP_PATH)).status_code == 401
            headers = {"X-API-Key": "test-key", "Accept": "application/json, text/event-stream"}
            get = await client.get(MCP_PATH, headers=headers)
            assert get.status_code == 405
            assert get.headers["Allow"] == "POST"

            request = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}
            accepted = await client.post(MCP_PATH, json=request, headers={**headers, "Host": "ml.example.test"})
            assert accepted.status_code == 200
            rejected = await client.post(MCP_PATH, json=request, headers={**headers, "Host": "invalid.example.test"})
            assert rejected.status_code == 421

    asyncio.run(exercise())
