"""更新检查器单元测试（桌面打包计划 Task 4）。

覆盖：parse_version / is_newer 边界、fetch_latest_release 成功与各类失败
静默降级 None、check_for_update 新/同/失败分支、start_update_checker
幂等 + UPDATE_CHECK_ENABLED 退出项、get_cached_update 非阻塞纯读。
所有网络调用一律 monkeypatch mock，绝不发出真实请求。
"""

import io
import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import core.update_checker as update_checker
from core.update_checker import (
    check_for_update,
    fetch_latest_release,
    get_cached_update,
    is_newer,
    parse_version,
    start_update_checker,
)

REPO = "susbc/Machine_Learning_Project"
RELEASE_PAYLOAD = {
    "tag_name": "v3.1.0",
    "html_url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
    "name": "v3.1.0",
    "published_at": "2026-11-21T00:00:00Z",
}


class _FakeResponse:
    """最小 urlopen 返回值替身：bytes 载荷 + 上下文管理协议。"""

    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _mock_urlopen(monkeypatch, body: bytes) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FakeResponse(body))


def test_parse_version():
    assert parse_version("v3.1.0") == (3, 1, 0)
    assert parse_version("3.0.0") == (3, 0, 0)
    assert parse_version("3.1") == (3, 1)
    assert parse_version("abc") is None
    assert parse_version("") is None
    assert parse_version("3.0.0.1") is None
    assert parse_version("3.x.0") is None


def test_is_newer():
    assert is_newer("v3.1.0", "3.0.0") is True
    assert is_newer("3.0.0", "3.0.0") is False
    assert is_newer("2.9.9", "3.0.0") is False
    assert is_newer("bad", "3.0.0") is False


def test_fetch_success(monkeypatch):
    _mock_urlopen(monkeypatch, json.dumps(RELEASE_PAYLOAD).encode("utf-8"))

    release = fetch_latest_release(REPO)

    assert release == {
        "tag_name": "v3.1.0",
        "html_url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
        "name": "v3.1.0",
        "published_at": "2026-11-21T00:00:00Z",
    }


def test_fetch_failures_return_none(monkeypatch):
    """网络错误/超时/403 限流/坏 JSON/缺字段 → 一律 None，绝不抛。"""

    def raise_urlerror(*args, **kwargs):
        raise urllib.error.URLError("network unreachable")

    def raise_timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    def raise_rate_limit(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://api.github.com/rate_limit", 403, "rate limited", {}, io.BytesIO(b"{}")
        )

    for boom in (raise_urlerror, raise_timeout, raise_rate_limit):
        monkeypatch.setattr(urllib.request, "urlopen", boom)
        assert fetch_latest_release(REPO) is None

    _mock_urlopen(monkeypatch, b"this is not json")
    assert fetch_latest_release(REPO) is None

    _mock_urlopen(monkeypatch, json.dumps(["not", "a", "dict"]).encode("utf-8"))
    assert fetch_latest_release(REPO) is None

    _mock_urlopen(monkeypatch, json.dumps({"tag_name": "v3.1.0"}).encode("utf-8"))
    assert fetch_latest_release(REPO) is None


def test_check_for_update(monkeypatch):
    monkeypatch.setattr(
        update_checker, "fetch_latest_release", lambda repo, timeout=5.0: dict(RELEASE_PAYLOAD)
    )
    assert check_for_update("3.0.0", REPO) == {
        "latest_version": "3.1.0",
        "url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
        "name": "v3.1.0",
        "published_at": "2026-11-21T00:00:00Z",
    }

    # fetch 失败 → None
    monkeypatch.setattr(update_checker, "fetch_latest_release", lambda repo, timeout=5.0: None)
    assert check_for_update("3.0.0", REPO) is None

    # 同版本（不新于 current）→ None
    same_version = dict(RELEASE_PAYLOAD, tag_name="v3.0.0")
    monkeypatch.setattr(
        update_checker, "fetch_latest_release", lambda repo, timeout=5.0: same_version
    )
    assert check_for_update("3.0.0", REPO) is None


def test_start_idempotent_and_opt_out(monkeypatch):
    started: list = []

    class _FakeThread:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def start(self):
            started.append(self.kwargs)

    monkeypatch.setattr(update_checker, "threading", SimpleNamespace(Thread=_FakeThread))
    monkeypatch.delenv("UPDATE_CHECK_ENABLED", raising=False)

    # 幂等：连续两次 start 只创建一个后台线程
    monkeypatch.setattr(update_checker, "_started", False)
    start_update_checker()
    start_update_checker()
    assert len(started) == 1
    assert started[0].get("daemon") is True

    # 退出项：UPDATE_CHECK_ENABLED=false → 不起线程
    monkeypatch.setattr(update_checker, "_started", False)
    monkeypatch.setenv("UPDATE_CHECK_ENABLED", "false")
    start_update_checker()
    assert len(started) == 1


def test_get_cached_update_non_blocking(monkeypatch):
    """纯读缓存：初始 None；写缓存后返回该值；全程绝不触发网络。"""

    def no_network(*args, **kwargs):
        raise AssertionError("get_cached_update 不得触发网络请求")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    monkeypatch.setattr(update_checker, "_cache", None)
    assert get_cached_update() is None

    cached = {
        "latest_version": "3.1.0",
        "url": "https://github.com/susbc/Machine_Learning_Project/releases/tag/v3.1.0",
        "name": "v3.1.0",
        "published_at": "2026-11-21T00:00:00Z",
    }
    monkeypatch.setattr(update_checker, "_cache", cached)
    assert get_cached_update() == cached
