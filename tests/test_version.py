"""VERSION 单一事实源测试（桌面打包计划 Task 3）。

覆盖：
- 开发态 APP_VERSION 与根 VERSION 文件一致；
- VERSION 缺失时回退 "0.0.0"；
- 冻结态从 sys._MEIPASS 读取 VERSION；
- FastAPI 元数据与 /health 均报告 APP_VERSION。
"""

import importlib
import sys


def test_app_version_matches_version_file():
    from core.version import APP_VERSION

    assert APP_VERSION == "3.0.0"


def test_missing_version_fallback(tmp_path, monkeypatch):
    """VERSION 路径指向不存在文件 → 重新加载后 APP_VERSION 回退 "0.0.0"。"""
    import core.version as version_module

    # 冻结态从 sys._MEIPASS 读 VERSION；tmp_path 内没有 VERSION 文件 → OSError → 回退。
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    try:
        importlib.reload(version_module)
        assert version_module.APP_VERSION == "0.0.0"
    finally:
        monkeypatch.undo()
        importlib.reload(version_module)
    # 恢复开发态读取：仍与根 VERSION 一致
    assert version_module.APP_VERSION == "3.0.0"


def test_frozen_version_reads_meipass(tmp_path, monkeypatch):
    """冻结态从 sys._MEIPASS/VERSION 读取版本号。"""
    import core.version as version_module

    (tmp_path / "VERSION").write_text("9.9.9\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    try:
        importlib.reload(version_module)
        assert version_module.APP_VERSION == "9.9.9"
    finally:
        monkeypatch.undo()
        importlib.reload(version_module)
    assert version_module.APP_VERSION == "3.0.0"


def test_health_reports_version():
    from fastapi.testclient import TestClient

    from backend.main import app
    from core.version import APP_VERSION

    assert TestClient(app).get("/health").json()["version"] == APP_VERSION


def test_app_metadata_version():
    from backend.main import app
    from core.version import APP_VERSION

    assert app.version == APP_VERSION
