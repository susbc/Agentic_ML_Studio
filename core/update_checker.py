"""GitHub Releases 后台更新检查器（桌面打包计划 §5.4）。

低频后台检查有无新版本，结果写入模块级线程安全缓存供 GET /api/update 读取：
- 网络错误 / 403 限流 / 超时 / 解析失败一律降级为 None（logging.debug，
  绝不抛、绝不阻塞请求线程）；
- start_update_checker() 幂等，daemon 线程不阻塞进程退出；
  UPDATE_CHECK_ENABLED=false 时不起线程（env 在 start 时读取）；
- 只提示 + 给下载链接，不自动下载/替换/重启。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from typing import Optional, TypedDict

from core.version import APP_VERSION

logger = logging.getLogger(__name__)

DEFAULT_GITHUB_REPO = "susbc/Machine_Learning_Project"
DEFAULT_INTERVAL_HOURS = 6.0
# 间隔上限（小时）：防超大正配置使 hours*3600 溢出 time.sleep（OverflowError）。
_MAX_INTERVAL_HOURS = 24 * 365
_FETCH_TIMEOUT_SECONDS = 5.0


class UpdateInfo(TypedDict):
    """/api/update 与前端更新横幅消费的新版本信息。"""

    latest_version: str
    url: str
    name: str
    published_at: str


# 模块级线程安全缓存：后台线程写、API 线程读（get_cached_update 非阻塞纯读）。
_cache: Optional[UpdateInfo] = None
_lock = threading.Lock()
_started = False


def parse_version(s: str) -> tuple[int, ...] | None:
    """解析 "vX.Y.Z"/"X.Y[.Z]" 为整数元组；非法（空串/非数字/非 1-3 段）→ None。"""
    if not isinstance(s, str):
        return None
    parts = s.strip().lstrip("v").split(".")
    if not 1 <= len(parts) <= 3:
        return None
    numbers = []
    for part in parts:
        if not part.isascii() or not part.isdigit():
            return None
        numbers.append(int(part))
    return tuple(numbers)


def is_newer(latest: str, current: str) -> bool:
    """latest 是否严格新于 current；任一解析失败 → False（绝不误报）。"""
    latest_tuple = parse_version(latest)
    current_tuple = parse_version(current)
    if latest_tuple is None or current_tuple is None:
        return False
    return latest_tuple > current_tuple


def fetch_latest_release(repo: str, timeout: float = _FETCH_TIMEOUT_SECONDS) -> dict | None:
    """GET 仓库最新 Release（tag_name/html_url/name/published_at 四键）；任何失败 → None。"""
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    request = urllib.request.Request(
        url,
        headers={
            # GitHub API 强制要求 User-Agent，缺失会 403
            "User-Agent": "agentic-ml-studio-update-checker",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict):
            logger.debug("GitHub Releases 响应非 JSON 对象: %s", url)
            return None
        required = ("tag_name", "html_url", "name", "published_at")
        if any(key not in payload for key in required):
            logger.debug("GitHub Releases 响应缺少字段 %s: %s", required, url)
            return None
        tag_name = payload["tag_name"]
        html_url = payload["html_url"]
        if not isinstance(tag_name, str) or not tag_name.strip():
            logger.debug("GitHub Releases tag_name 非法: %r", tag_name)
            return None
        if not isinstance(html_url, str) or not html_url.strip():
            logger.debug("GitHub Releases html_url 非法: %r", html_url)
            return None
        return {
            "tag_name": tag_name,
            "html_url": html_url,
            "name": payload["name"],
            "published_at": payload["published_at"],
        }
    except Exception as exc:  # 超时/403 限流/DNS/坏 JSON——统一静默降级
        logger.debug("获取 GitHub 最新 Release 失败（降级为 None）: %s", exc)
        return None


def check_for_update(current: str, repo: str) -> UpdateInfo | None:
    """有新版 → UpdateInfo；无新版 / 检查失败 → None。"""
    release = fetch_latest_release(repo)
    if release is None:
        return None
    latest_version = release["tag_name"].strip().lstrip("v")
    if not is_newer(latest_version, current):
        return None
    return UpdateInfo(
        latest_version=latest_version,
        url=release["html_url"],
        name=release["name"],
        published_at=release["published_at"],
    )


def _env_enabled() -> bool:
    """UPDATE_CHECK_ENABLED（默认 true）：仅显式真值启用。"""
    return os.getenv("UPDATE_CHECK_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}


def _env_interval_hours() -> float:
    """UPDATE_CHECK_INTERVAL_HOURS（默认 6）：非法/<=0 回退默认，超大值钳制。"""
    raw = os.getenv("UPDATE_CHECK_INTERVAL_HOURS", "").strip()
    try:
        hours = float(raw) if raw else DEFAULT_INTERVAL_HOURS
    except ValueError:
        hours = DEFAULT_INTERVAL_HOURS
    if hours <= 0:
        return DEFAULT_INTERVAL_HOURS
    return min(hours, _MAX_INTERVAL_HOURS)


def _env_repo() -> str:
    """UPDATE_GITHUB_REPO（默认 susbc/Machine_Learning_Project）。"""
    return os.getenv("UPDATE_GITHUB_REPO", DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO


def _checker_loop(repo: str, interval_hours: float) -> None:
    """后台循环：启动立即检查一次，之后每 interval_hours 复查一次写缓存。"""
    global _cache
    interval_seconds = interval_hours * 3600
    while True:
        try:
            update = check_for_update(APP_VERSION, repo)
        except Exception as exc:  # 防御兜底：check_for_update 理论上不抛，循环绝不因异常退出
            logger.debug("更新检查异常（降级为 None）: %s", exc)
            update = None
        with _lock:
            _cache = update
        try:
            time.sleep(interval_seconds)
        except Exception as exc:  # sleep 溢出/平台异常：安全退出循环（降级为不检查），不 busy-loop
            logger.debug("更新检查休眠失败（退出循环，降级为不检查）: %s", exc)
            break


def start_update_checker() -> None:
    """幂等启动后台检查线程（lifespan 调用）；UPDATE_CHECK_ENABLED 关闭时不起线程。"""
    global _started
    if not _env_enabled():
        logger.debug("更新检查已禁用（UPDATE_CHECK_ENABLED），不启动后台线程")
        return
    with _lock:
        if _started:
            return
        _started = True
    repo = _env_repo()
    interval_hours = _env_interval_hours()
    try:
        threading.Thread(
            target=_checker_loop,
            args=(repo, interval_hours),
            name="update-checker",
            daemon=True,
        ).start()
    except Exception as exc:
        # 线程启动失败（如资源耗尽）：回滚标志位以便后续重试，绝不向调用方抛
        with _lock:
            _started = False
        logger.debug("更新检查线程启动失败（降级为不检查）: %s", exc)
        return
    logger.debug("更新检查后台线程已启动: repo=%s interval=%sh", repo, interval_hours)


def get_cached_update() -> UpdateInfo | None:
    """非阻塞读缓存（不发起任何网络请求），供 GET /api/update 使用。"""
    with _lock:
        return _cache
