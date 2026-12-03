"""Read the cached result of the desktop installer update check."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from core.update_checker import get_cached_update
from core.version import APP_VERSION

router = APIRouter(tags=["Update"])


@router.get("/api/update")
def get_update_status() -> dict[str, Any]:
    """Expose update metadata without making a network request."""
    cached = get_cached_update()
    return {
        "update_available": cached is not None,
        "current_version": APP_VERSION,
        "latest_version": None,
        "url": None,
        "name": None,
        "published_at": None,
        **(cached or {}),
    }
