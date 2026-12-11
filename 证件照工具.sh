#!/usr/bin/env bash
# 证件照工具 Linux 启动器（统信 UOS / 银河麒麟等）
#
# 依赖本机已安装 Python 3.10+ 及 requirements.txt 所列依赖（含 tkinter、
# numpy、opencv、Pillow、fastapi、onnxruntime、pywebview 等）。
# 包内附带的便携运行时为 Windows 版，Linux 下使用系统 Python 启动。
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PY="${PYTHON:-python3}"
export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" apps/launcher.py "$@"
