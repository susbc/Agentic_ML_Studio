"""Check for compatible GitHub Release installers in the desktop app."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import re
import ssl
import sys
import threading
import time
import urllib.request
from typing import TypedDict

from requests import certs

from core.version import APP_VERSION

logger = logging.getLogger(__name__)

DEFAULT_GITHUB_REPO = "susbc/Machine_Learning_Project"
DEFAULT_INTERVAL_HOURS = 6.0
_MAX_INTERVAL_HOURS = 24 * 365
_FETCH_TIMEOUT_SECONDS = 5.0
_REPO_PATTERN = re.compile(r"[a-zA-Z0-9-]+/[a-zA-Z0-9._-]+")
_VERSION_PATTERN = re.compile(r"v?([0-9]+(?:\.[0-9]+){0,2})")


class UpdateInfo(TypedDict):
    """Metadata and trusted download URL for a compatible installer."""

    latest_version: str
    url: str
    name: str
    published_at: str
    asset_name: str
    release_url: str


# Only the background thread fetches release metadata. The API reads this cache.
_cache: UpdateInfo | None = None
_lock = threading.Lock()
_started = False


def parse_version(value: str) -> tuple[int, ...] | None:
    """Parse a stable numeric tag or an installed version with an optional v."""
    if not isinstance(value, str):
        return None
    match = _VERSION_PATTERN.fullmatch(value.strip())
    if match is None:
        return None
    try:
        return tuple(int(part) for part in match[1].split("."))
    except ValueError:
        return None


def is_newer(latest: str, current: str) -> bool:
    latest_tuple = parse_version(latest)
    current_tuple = parse_version(current)
    if latest_tuple is None or current_tuple is None:
        return False
    return (latest_tuple + (0, 0, 0))[:3] > (current_tuple + (0, 0, 0))[:3]


def _valid_repo(repo: str) -> bool:
    return bool(_REPO_PATTERN.fullmatch(repo)) and repo.split("/")[1] not in {".", ".."}


def fetch_releases(repo: str, timeout: float = _FETCH_TIMEOUT_SECONDS) -> list[dict]:
    """Fetch the latest page of public releases, with a bounded network timeout."""
    if not _valid_repo(repo):
        logger.debug("更新检查仓库配置无效，预期 owner/repo")
        return []
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases?per_page=100",
        headers={
            "User-Agent": "agentic-ml-studio-update-checker",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        # A frozen app can carry OpenSSL without the interpreter's original CA directory.
        context = ssl.create_default_context()
        context.load_verify_locations(cafile=certs.where())
        with urllib.request.urlopen(
            request, timeout=timeout, context=context
        ) as response:
            payload = json.loads(response.read())
    except Exception as exc:
        logger.debug("获取 GitHub Releases 失败: %s", exc)
        return []
    if not isinstance(payload, list):
        logger.debug("GitHub Releases 响应不是列表")
        return []
    return [release for release in payload if isinstance(release, dict)]


def _installer_target() -> tuple[str, str, str] | None:
    os_target = {
        "Darwin": ("macos", "dmg"),
        "Windows": ("windows", "exe"),
        "Linux": ("linux", "deb"),
    }.get(platform.system())
    arch = {
        "x86_64": "x64",
        "amd64": "x64",
        "arm64": "arm64",
        "aarch64": "arm64",
    }.get(platform.machine().lower())
    if os_target is None or arch is None:
        return None
    os_name, extension = os_target
    if os_name == "windows" and arch != "x64":
        return None
    return os_name, arch, extension


def _release_update(
    release: dict, repo: str, target: tuple[str, str, str]
) -> UpdateInfo | None:
    if release.get("draft") is not False or release.get("prerelease") is not False:
        return None
    published_at = release.get("published_at")
    assets = release.get("assets")
    if (
        not isinstance(published_at, str)
        or not published_at
        or not isinstance(assets, list)
    ):
        return None

    tag = release["tag_name"].strip()
    version = tag.removeprefix("v")
    os_name, arch, extension = target
    asset_name = f"agentic-ml-studio-{version}-{os_name}-{arch}.{extension}"
    repo_url = f"https://github.com/{repo}"
    asset_path = f"/releases/download/{tag}/{asset_name}"
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("name") != asset_name:
            continue
        size = asset.get("size")
        if asset.get("state") != "uploaded" or type(size) is not int or size <= 0:
            continue
        expected = asset.get("browser_download_url")
        if not isinstance(expected, str):
            continue
        # GitHub repository names are case-insensitive. Require the exact tag and asset path.
        if (
            expected[: len(repo_url)].lower() != repo_url.lower()
            or expected[len(repo_url) :] != asset_path
        ):
            continue
        name = release.get("name")
        return UpdateInfo(
            latest_version=version,
            url=repo_url + asset_path,
            name=name if isinstance(name, str) and name else tag,
            published_at=published_at,
            asset_name=asset_name,
            release_url=f"{repo_url}/releases/tag/{tag}",
        )
    return None


def check_for_update(current: str, repo: str) -> UpdateInfo | None:
    """Choose the newest stable release that supplies an installer for this desktop."""
    target = _installer_target()
    if target is None or parse_version(current) is None:
        return None
    latest_version = current
    update = None
    for release in fetch_releases(repo):
        if not is_newer(release.get("tag_name"), latest_version):
            continue
        candidate = _release_update(release, repo, target)
        if candidate is not None:
            latest_version = candidate["latest_version"]
            update = candidate
    return update


def _env_enabled() -> bool:
    return os.getenv("UPDATE_CHECK_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _env_interval_hours() -> float:
    raw = os.getenv("UPDATE_CHECK_INTERVAL_HOURS", "").strip()
    try:
        hours = float(raw) if raw else DEFAULT_INTERVAL_HOURS
    except ValueError:
        hours = DEFAULT_INTERVAL_HOURS
    if not math.isfinite(hours) or hours <= 0:
        return DEFAULT_INTERVAL_HOURS
    return min(hours, _MAX_INTERVAL_HOURS)


def _env_repo() -> str:
    return (
        os.getenv("UPDATE_GITHUB_REPO", DEFAULT_GITHUB_REPO).strip()
        or DEFAULT_GITHUB_REPO
    )


def _checker_loop(repo: str, interval_hours: float) -> None:
    global _cache
    interval_seconds = interval_hours * 3600
    while True:
        try:
            update = check_for_update(APP_VERSION, repo)
        except Exception as exc:
            logger.debug("更新检查异常: %s", exc)
            update = None
        with _lock:
            _cache = update
        try:
            time.sleep(interval_seconds)
        except Exception as exc:
            logger.debug("更新检查休眠失败: %s", exc)
            break


def start_update_checker() -> None:
    """Start the update thread once, only for an installed desktop app."""
    global _started
    if not getattr(sys, "frozen", False) or not _env_enabled():
        return
    repo = _env_repo()
    if _installer_target() is None or not _valid_repo(repo):
        return
    with _lock:
        if _started:
            return
        _started = True
    interval_hours = _env_interval_hours()
    try:
        threading.Thread(
            target=_checker_loop,
            args=(repo, interval_hours),
            name="update-checker",
            daemon=True,
        ).start()
    except Exception as exc:
        with _lock:
            _started = False
        logger.debug("更新检查线程启动失败: %s", exc)
        return
    logger.debug("更新检查后台线程已启动: repo=%s interval=%sh", repo, interval_hours)


def get_cached_update() -> UpdateInfo | None:
    with _lock:
        return _cache.copy() if _cache is not None else None
