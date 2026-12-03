#!/usr/bin/env bash
# Run inside the native manylinux_2_28 image with repository at /src and output at /out.
set -euo pipefail

cd /src
build_dir="$(mktemp -d)"
/opt/python/cp312-cp312/bin/python -m venv "$build_dir/venv"
python_exec="$build_dir/venv/bin/python"
"$python_exec" packaging/install_desktop_dependencies.py
"$python_exec" -m PyInstaller agentic_ml_studio.spec --noconfirm \
    --workpath "$build_dir/pyinstaller" --distpath /out
"$python_exec" packaging/linux/check_elf.py /out/agentic-ml-studio "$1"
"$python_exec" packaging/smoke.py /out/agentic-ml-studio/agentic-ml-studio
