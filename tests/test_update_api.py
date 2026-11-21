"""/api/update 端点与 lifespan 接线测试（桌面打包计划 Task 5）。

覆盖：有新版/无新版的响应形状（钉死六字段）、lifespan 启动更新检查线程、
未设 API_KEY 时非回环客户端 403（仿 tests/test_api_auth.py）。
get_cached_update / start_update_checker 全部 monkeypatch，绝不发真实请求。
"""

import asyncio

import httpx
from fastapi.testclient import TestClient

import backend.api.update as update_api
import backend.main as main_module
from backend.main import app
from core.version import APP_VERSION

CACHED_UPDATE = {
    "latest_version": "3.1.0",
    "url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
    "name": "v3.1.0",
    "published_at": "2026-11-21T00:00:00Z",
}


def test_update_available(monkeypatch):
    """缓存有新版 → update_available True + 六字段形状钉死。"""
    monkeypatch.setattr(update_api, "get_cached_update", lambda: dict(CACHED_UPDATE))

    response = TestClient(app).get("/api/update")

    assert response.status_code == 200
    assert response.json() == {
        "update_available": True,
        "current_version": APP_VERSION,
        "latest_version": "3.1.0",
        "url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
        "name": "v3.1.0",
        "published_at": "2026-11-21T00:00:00Z",
    }


def test_no_update(monkeypatch):
    """缓存为空（无新版/检查失败）→ update_available False，其余字段 None。"""
    monkeypatch.setattr(update_api, "get_cached_update", lambda: None)

    response = TestClient(app).get("/api/update")

    assert response.status_code == 200
    assert response.json() == {
        "update_available": False,
        "current_version": APP_VERSION,
        "latest_version": None,
        "url": None,
        "name": None,
        "published_at": None,
    }


def test_lifespan_starts_checker(monkeypatch):
    """lifespan 启动（yield 前）恰好调用一次 start_update_checker。"""
    calls: list = []
    monkeypatch.setattr(main_module, "start_update_checker", lambda: calls.append(True))

    with TestClient(app):
        pass

    assert len(calls) == 1


def test_non_local_rejected_without_api_key(monkeypatch):
    """仿 tests/test_api_auth.py：未设 API_KEY 时 /api/update 拒绝非回环客户端。"""
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("ALLOW_NETWORK_API_WITHOUT_AUTH", raising=False)

    async def call(client_host):
        transport = httpx.ASGITransport(app=app, client=(client_host, 54321))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            return await http.get("/api/update")

    # 远程客户端：未鉴权暴露面必须被拒绝
    assert asyncio.run(call("203.0.113.5")).status_code == 403
    # 本机回环：保持本地开发体验
    assert asyncio.run(call("127.0.0.1")).status_code == 200
