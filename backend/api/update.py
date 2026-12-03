"""更新提示 API（桌面打包计划 §5.4）：暴露后台更新检查器的缓存结果。

GET /api/update 只做非阻塞纯读（绝不触发网络请求），供前端全局横幅展示
「发现新版本 + 下载链接」；受 main.py 现有回环/API_KEY 鉴权中间件保护。
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from core.update_checker import get_cached_update
from core.version import APP_VERSION

router = APIRouter(tags=["Update"])


@router.get("/api/update")
def get_update_status() -> Dict[str, Any]:
    """返回更新状态：无新版/检查失败 → update_available False，其余字段 None。"""
    cached = get_cached_update()
    if cached:
        return {
            "update_available": True,
            "current_version": APP_VERSION,
            "latest_version": cached.get("latest_version"),
            "url": cached.get("url"),
            "name": cached.get("name"),
            "published_at": cached.get("published_at"),
        }
    return {
        "update_available": False,
        "current_version": APP_VERSION,
        "latest_version": None,
        "url": None,
        "name": None,
        "published_at": None,
    }
