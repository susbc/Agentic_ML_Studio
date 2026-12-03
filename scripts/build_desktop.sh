#!/usr/bin/env bash
# 桌面打包一键构建脚本（桌面打包计划 Task 8 / spec §5.5）。
#
# 流程：前端构建（npm ci + vite build）→ 安装构建期依赖（requirements-build.txt）
# → PyInstaller 冻结（agentic_ml_studio.spec，onedir；macOS 额外产出 .app）。
# 产物：
#   - dist/agentic-ml-studio/            （Win/Linux onedir；macOS 上被 .app 收纳）
#   - dist/Agentic ML Studio.app         （仅 macOS）
#
# 用法：bash scripts/build_desktop.sh
# 可用环境变量覆盖：PYTHON（默认仓库 .venv/bin/python）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    echo "错误：找不到 Python 解释器 $PYTHON（先创建 .venv 或设 PYTHON=...）" >&2
    exit 1
fi

echo "==> [1/4] 前端依赖安装（npm --prefix frontend ci）"
npm --prefix frontend ci

echo "==> [2/4] 前端构建（npm --prefix frontend run build → frontend/dist）"
npm --prefix frontend run build

echo "==> [3/4] 安装构建期依赖（requirements-build.txt：pyinstaller + hooks）"
"$PYTHON" -m pip install -r requirements-build.txt

echo "==> [4/4] PyInstaller 冻结（agentic_ml_studio.spec --noconfirm）"
"$PYTHON" -m PyInstaller agentic_ml_studio.spec --noconfirm

echo
echo "构建完成，产物："
if [[ -d "$ROOT/dist/Agentic ML Studio.app" ]]; then
    echo "  - $ROOT/dist/Agentic ML Studio.app"
fi
if [[ -d "$ROOT/dist/agentic-ml-studio" ]]; then
    echo "  - $ROOT/dist/agentic-ml-studio/"
fi
echo "headless 冒烟：LAUNCHER_NO_BROWSER=1 \"dist/Agentic ML Studio.app/Contents/MacOS/agentic-ml-studio\""
