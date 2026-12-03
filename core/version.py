"""应用版本单一事实源（桌面打包计划 §5.1）。

版本号只存放在仓库根目录 ``VERSION`` 文件中：
- 开发态（frozen=False）读取 ``PROJECT_ROOT/VERSION``；
- PyInstaller 冻结态读取 ``sys._MEIPASS/VERSION``（spec datas 已捆绑）；
- 文件缺失/不可读时回退 ``"0.0.0"``，绝不抛异常。

后端各模块（FastAPI 元数据、/health、更新检查器、/api/update）统一
从本模块导入 ``APP_VERSION``，禁止再写死版本号。
"""

import sys
from pathlib import Path

_FALLBACK_VERSION = "0.0.0"


def _version_file_path() -> Path:
    """返回当前运行形态下 VERSION 文件的路径。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", "")) / "VERSION"
    return Path(__file__).resolve().parents[1] / "VERSION"


def read_version() -> str:
    """读取版本号；任何 OSError（缺失/不可读）回退 "0.0.0"。"""
    try:
        return _version_file_path().read_text(encoding="utf-8").strip()
    except OSError:
        return _FALLBACK_VERSION


APP_VERSION = read_version()
