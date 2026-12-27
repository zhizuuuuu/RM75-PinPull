#!/usr/bin/env bash
# Set up the collaborator's CPU environment only. No device SDK or service.
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in python3.10 patch; do
    if ! command -v "$tool" >/dev/null; then
        echo "缺少 $tool，请在 Ubuntu 22.04 中安装 python3.10、python3.10-venv 和 patch。" >&2
        exit 1
    fi
done
envdir=.venv-rm75
if [[ ! -e "$envdir" ]]; then
    python3.10 -m venv "$envdir"
fi
py="$envdir/bin/python"
if [[ ! -f "$envdir/pyvenv.cfg" || ! -x "$py" ]] || ! "$py" -c 'import sys; sys.exit(sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 10))'; then
    echo "$envdir 需要是有效的 Python 3.10 虚拟环境。已有文件未覆盖。" >&2
    exit 1
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$py" -m pip install --only-binary=:all: --timeout 90 -r requirements-offline.txt
"$py" -m pip install --only-binary=:all: --timeout 90 \
    --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
"$py" -m pip check
"$py" -B tools/check_offline.py
"$py" -B tools/demo_rl.py
echo '离线检查、首轮拟合、更新和交接演练均已完成。后续可用 source .venv-rm75/bin/activate 激活环境。'
