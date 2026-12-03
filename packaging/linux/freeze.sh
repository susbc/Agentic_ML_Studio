#!/usr/bin/env bash
# Run inside the native manylinux_2_28 image with repository at /src and output at /out.
set -euo pipefail

cd /src
build_dir="$(mktemp -d)"
export ML_ARTIFACT_ROOT="$build_dir/artifacts"
export ML_RUNTIME_STATE_DIR="$build_dir/runtime-state"
export LLM_CONFIG_PATH="$build_dir/config/llm_providers.json"
export UPDATE_CHECK_ENABLED=false
# manylinux's wheel-building CPython is static. PyInstaller needs shared libpython.
export UV_PYTHON_INSTALL_DIR="$build_dir/python"
python_target="cpython-3.12.16-linux-$(uname -m)-gnu"
uv python install "$python_target" --no-bin
managed_python="$(uv python find --managed-python "$python_target")"
"$managed_python" -m venv "$build_dir/venv"
python_exec="$build_dir/venv/bin/python"
"$python_exec" packaging/install_desktop_dependencies.py
"$python_exec" -m PyInstaller agentic_ml_studio.spec --noconfirm \
    --workpath "$build_dir/pyinstaller" --distpath /out
"$python_exec" packaging/linux/check_elf.py /out/agentic-ml-studio "$1"
"$python_exec" packaging/smoke.py /out/agentic-ml-studio/agentic-ml-studio
